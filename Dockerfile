FROM rust:bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
RUN cargo build --locked --release -p pocketnpu-cli

FROM debian:bookworm-slim
LABEL org.opencontainers.image.source="https://github.com/Sharmapank-j/pocketnpu" \
      org.opencontainers.image.description="PocketNPU CLI for local GGUF inference on Linux" \
      org.opencontainers.image.licenses="Apache-2.0 OR MIT"
COPY --from=builder /src/target/release/pocketnpu /usr/local/bin/
COPY LICENSE-APACHE LICENSE-MIT crates/pocketnpu-core/assets/NOTICE.txt /usr/share/doc/pocketnpu/
USER 65532:65532
ENTRYPOINT ["pocketnpu"]
CMD ["version"]
