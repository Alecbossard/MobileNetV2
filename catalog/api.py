"""Local HTTP service for ranking catalog listings by inconsistency score."""

import argparse
import base64
import binascii
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from catalog import ATTRIBUTE_KEYS


MAX_BATCH_SIZE = 32
MAX_IMAGE_BYTES = 2 * 1024**2
MAX_IMAGE_PIXELS = 16_000_000
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

NonemptyKey = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
AttributeKey = Annotated[str, StringConstraints(min_length=1, max_length=128)]
AttributeValue = Annotated[str, StringConstraints(strip_whitespace=True, max_length=256)]


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: NonemptyKey
    title: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1024)] | None = None
    attributes: dict[AttributeKey, AttributeValue] | None = Field(
        default=None, max_length=len(ATTRIBUTE_KEYS),
        description="Recognized fields: brand, color, material and product_type.",
    )
    image_base64: str | None = Field(
        default=None, min_length=1, max_length=4 * ((MAX_IMAGE_BYTES + 2) // 3),
        description="Standard base64 of a JPEG, PNG or WebP up to 2 MiB and 16 megapixels.",
    )


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    listings: list[Listing] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class RankedListing(BaseModel):
    id: str
    score: float = Field(ge=0, le=1)
    rank: int


class Ranking(BaseModel):
    model: str
    ranked: list[RankedListing]


def decode_image(encoded: str) -> bytes:
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("image_base64 must contain standard base64") from error
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("image must be at most 2 MiB")
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in IMAGE_FORMATS:
                raise ValueError("image must be JPEG, PNG or WebP")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("image must be at most 16 megapixels")
            image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("image_base64 must contain a readable JPEG, PNG or WebP image") from error
    return image_bytes


def create_app(scorer, *, identity=None) -> FastAPI:
    app = FastAPI(title="Catalog Consistency", version="1.0")
    inference_lock = Lock()
    if identity is not None:
        from preprod.service import instrument

        instrument(app, identity, scorer.selected)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        details = [
            {key: issue[key] for key in ("loc", "msg", "type")}
            for issue in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok", "model": scorer.selected,
            **(identity.as_dict() if identity is not None else {}),
        }

    @app.post("/score", response_model=Ranking)
    def score(batch: Batch, request: Request) -> Ranking:
        ids = [listing.id for listing in batch.listings]
        if len(set(ids)) != len(ids):
            raise HTTPException(status_code=422, detail="listing IDs must be unique within the batch")

        rows = []
        for listing in batch.listings:
            title = listing.title or None
            raw_attributes = listing.attributes or {}
            attributes = {key.strip().casefold(): value for key, value in raw_attributes.items()}
            unknown = sorted(attributes.keys() - ATTRIBUTE_KEYS)
            if unknown or len(attributes) != len(raw_attributes):
                message = f"unsupported attributes: {', '.join(unknown)}" if unknown else "attribute names must be unique"
                raise HTTPException(status_code=422, detail={"id": listing.id, "message": message})
            attributes = {key: value for key, value in attributes.items() if value}
            try:
                image = decode_image(listing.image_base64) if listing.image_base64 is not None else None
            except ValueError as error:
                raise HTTPException(status_code=422, detail={"id": listing.id, "message": str(error)}) from error
            if title is None and not attributes and image is None:
                raise HTTPException(
                    status_code=422, detail={"id": listing.id, "message": "provide at least one modality"}
                )
            rows.append({"id": listing.id, "title": title, "attributes": attributes or None, "image": image})

        request.state.listings = len(rows)
        with inference_lock:
            scores = scorer.score(rows)
        ranked = sorted(zip(ids, scores, strict=True), key=lambda item: (-item[1], item[0]))
        return Ranking(
            model=scorer.selected,
            ranked=[
                RankedListing(id=listing_id, score=float(value), rank=rank)
                for rank, (listing_id, value) in enumerate(ranked, start=1)
            ],
        )

    return app


def main() -> None:
    import uvicorn

    from catalog.model import CatalogScorer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("models/catalog"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(CatalogScorer(args.bundle)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
