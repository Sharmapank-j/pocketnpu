package com.pocketnpu.app;

import android.content.ContentResolver;
import android.graphics.Bitmap;
import android.net.Uri;
import com.pocketnpu.engine.VisionPreprocessor;
import java.io.IOException;

/** App-layer adapter delegating photo preprocessing & classification to {@link VisionPreprocessor}. */
final class PhotoInput {
    final String evidence;
    final Bitmap thumbnail;
    final byte[] packet;

    private PhotoInput(String evidence, Bitmap thumbnail, byte[] packet) {
        this.evidence = evidence;
        this.thumbnail = thumbnail;
        this.packet = packet;
    }

    static PhotoInput classify(ContentResolver resolver, Uri uri) throws IOException {
        VisionPreprocessor.PreparedPhoto prep = VisionPreprocessor.prepareFromUri(resolver, uri);
        return new PhotoInput(prep.fallbackEvidence, prep.thumbnail, prep.rgbPacket);
    }
}
