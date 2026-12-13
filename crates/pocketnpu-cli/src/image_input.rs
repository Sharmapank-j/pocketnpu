use base64::{engine::general_purpose::STANDARD, Engine};
use image::{imageops::FilterType, GenericImageView, ImageDecoder, ImageReader};
use pocketnpu_core::{tokenizer::ChatMessage, vision, vision_vlm::RgbImageInput};
use serde::Deserialize;
use std::io::Cursor;

const MAX_IMAGE_FILE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_DECODED_IMAGE_DIM: u32 = 4096;

/// Decode JPEG or PNG bytes into a full-resolution `RgbImageInput` (with decompression-bomb
/// dimension checks before full allocation).
pub(crate) fn decode_rgb_image(bytes: &[u8]) -> Result<RgbImageInput, String> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| "Provide a JPEG or PNG image.".to_string())?;
    let format = reader
        .format()
        .ok_or_else(|| "Provide a JPEG or PNG image.".to_string())?;
    if !matches!(format, image::ImageFormat::Jpeg | image::ImageFormat::Png) {
        return Err("Provide a JPEG or PNG image.".to_string());
    }
    let decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || w > MAX_DECODED_IMAGE_DIM || h > MAX_DECODED_IMAGE_DIM {
        return Err(format!(
            "Image dimensions {w}x{h} outside safe bounds (1..={MAX_DECODED_IMAGE_DIM})."
        ));
    }
    let dyn_img = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    let rgb = dyn_img.to_rgb8();
    RgbImageInput::new(w as usize, h as usize, rgb.into_raw()).map_err(|e| e.to_string())
}

pub(crate) fn read_rgb_image(path: &str) -> Result<RgbImageInput, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("Failed to inspect '{path}': {e}"))?;
    if meta.len() > MAX_IMAGE_FILE_BYTES {
        return Err(format!(
            "Image file '{path}' ({} B) exceeds 32 MiB limit.",
            meta.len()
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read '{path}': {e}"))?;
    decode_rgb_image(&bytes)
}

pub(crate) fn read_pixels(path: &str) -> Result<Vec<u8>, String> {
    use std::io::Read;
    const MAX_BYTES: u64 = 64 * 1024 * 1024;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(MAX_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("Choose an image file under 64 MiB.".into());
    }
    pixels(&bytes)
}

pub(crate) fn pixels(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_decoder()
        .map_err(|e| e.to_string())?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > 16_000_000 {
        return Err("Choose an image with at most 16 million pixels.".into());
    }
    let orientation = decoder.orientation().map_err(|e| e.to_string())?;
    let image = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    // Crop first to avoid upscaling an entire panorama. The crop matches a resize
    // of the shorter side to 256 followed by a centered 224-pixel square.
    let crop = ((u64::from(w.min(h)) * 224 + 128) / 256).max(1) as u32;
    let square = image
        .view((w - crop) / 2, (h - crop) / 2, crop, crop)
        .to_image();
    let mut crop = image::DynamicImage::ImageRgba8(image::imageops::resize(
        &square,
        224,
        224,
        FilterType::Triangle,
    ));
    crop.apply_orientation(orientation);
    Ok(crop.into_rgb8().into_raw())
}

#[derive(Deserialize)]
pub(crate) struct ApiMessage {
    role: String,
    content: Content,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part {
    Text { text: String },
    ImageUrl { image_url: Url },
}
#[derive(Deserialize)]
struct Url {
    url: String,
}

impl ApiMessage {
    pub(crate) fn into_chat_with_images(
        self,
        remaining: &mut usize,
        append_fallback_labels: bool,
    ) -> Result<(ChatMessage, Vec<RgbImageInput>), String> {
        let role = match self.role.as_str() {
            "developer" => "system",
            "system" | "user" | "assistant" => &self.role,
            _ => {
                return Err(
                    "Supported message roles are system, developer, user, and assistant.".into(),
                )
            }
        }
        .to_owned();
        let mut decoded_images = Vec::new();
        let content = match self.content {
            Content::Text(s) => s,
            Content::Parts(parts) => {
                let mut text = Vec::new();
                for part in parts {
                    match part {
                        Part::Text { text: s } => text.push(s),
                        Part::ImageUrl { image_url } => {
                            if role != "user" || *remaining == 0 {
                                return Err(
                                    "Use at most four images in user messages per request.".into(),
                                );
                            }
                            *remaining -= 1;
                            let encoded = image_url
                                .url
                                .strip_prefix("data:image/jpeg;base64,")
                                .or_else(|| image_url.url.strip_prefix("data:image/png;base64,"))
                                .ok_or("Provide an inline JPEG or PNG base64 data URL.")?;
                            let bytes = STANDARD
                                .decode(encoded)
                                .map_err(|_| "Invalid image base64.")?;
                            let rgb = decode_rgb_image(&bytes)?;
                            if append_fallback_labels {
                                text.push(vision::image_context(&pixels(&bytes)?)?);
                            }
                            decoded_images.push(rgb);
                        }
                    }
                }
                text.join("\n")
            }
        };
        Ok((ChatMessage { role, content }, decoded_images))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_parts_and_local_image_policy() {
        let parse = |json| {
            serde_json::from_str::<ApiMessage>(json)
                .unwrap()
                .into_chat_with_images(&mut 4, true)
                .map(|(m, _)| m)
        };
        let m = parse(r#"{"role":"developer","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]}"#).unwrap();
        assert_eq!(
            (m.role.as_str(), m.content.as_str()),
            ("system", "one\ntwo")
        );
        assert!(parse(r#"{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://unused.invalid/a.png"}}]}"#).is_err());
        assert!(pixels(b"invalid").is_err());
    }
}
