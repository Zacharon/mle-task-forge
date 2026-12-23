# The image submissions run in: Python and the locked packages, nothing from this
# repository. Build it with `forge sandbox build`, which sends only this file,
# pyproject.toml and uv.lock to Docker.
FROM ghcr.io/astral-sh/uv:0.12.15@sha256:62f8c047d0a0e9ece6b53fc63df902585a67a47a7f318ddec4a37db586edc8e3 AS uv

FROM python:3.12.16-bookworm@sha256:1881c05f01b230414fa4b1fc23f0ac4890a34d1ebdfddbf8e06324dc0bf02ff3 AS build
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /build/
WORKDIR /build
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON=/usr/local/bin/python3.12 UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1
RUN uv sync --frozen --no-dev --no-install-project \
 && mkdir /libs && cp /usr/lib/*-linux-gnu/libgomp.so.1 /libs/

FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
# LightGBM needs libgomp, which the slim image leaves out.
COPY --from=build /libs/ /usr/local/lib/
COPY --from=build /opt/venv /opt/venv
RUN ldconfig && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin submission
ENV PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin
USER 10001:10001
