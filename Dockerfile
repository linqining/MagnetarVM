# Multi-stage reproducible Linux build for MagnetarVM (`cargo-magnetar` + benchmarks)
FROM rust:1.85-bookworm AS builder

WORKDIR /src
RUN rustup component add rust-src && rustup target add wasm32-unknown-unknown

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY templates ./templates
COPY examples ./examples

# Build native CLI & WASM verifier with portable x86_64/arm64 runtime SIMD dispatch
RUN cargo build --release -p cargo-magnetar \
 && cargo build --release -p magnetar-verifier-wasm --target wasm32-unknown-unknown

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/target/release/cargo-magnetar /usr/local/bin/cargo-magnetar
COPY --from=builder /src/target/wasm32-unknown-unknown/release/magnetar_verifier_wasm.wasm /usr/local/share/magnetar/magnetar_verifier.wasm

ENTRYPOINT ["cargo-magnetar"]
CMD ["help"]
