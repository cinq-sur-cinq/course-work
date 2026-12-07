"""HTTP interface for the fixed Reed–Solomon codec."""

from http import HTTPStatus
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .codec import K, M, N, RS, UncorrectableError
from .field import FIELD_SIZE

Symbol = Annotated[int, Field(strict=True, ge=0, lt=FIELD_SIZE)]


class CodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n: Annotated[int, Field(strict=True, ge=N, le=N)] = N
    k: Annotated[int, Field(strict=True, ge=K, le=K)] = K
    m: Annotated[int, Field(strict=True, ge=M, le=M)] = M


class EncodeRequest(CodeRequest):
    message: Annotated[list[Symbol], Field(min_length=K, max_length=K)]


class DecodeRequest(CodeRequest):
    codeword: Annotated[list[Symbol], Field(min_length=N, max_length=N)]


class EncodedResponse(BaseModel):
    codeword: list[int]


class DecodedResponse(BaseModel):
    message: list[int]
    codeword: list[int]
    corrected_positions: list[int]


app = FastAPI(title="Reed–Solomon RS(255, 223)")
codec = RS()


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
    # Keep offending values out of the response, even when they are not valid JSON.
    detail = [
        {"loc": issue["loc"], "msg": issue["msg"], "type": issue["type"]}
        for issue in error.errors()
    ]
    return JSONResponse(status_code=HTTPStatus.UNPROCESSABLE_ENTITY, content={"detail": detail})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/encode")
def encode(request: EncodeRequest) -> EncodedResponse:
    return EncodedResponse(codeword=list(codec.encode(request.message)))


@app.post("/decode", responses={409: {"description": "Uncorrectable codeword"}})
def decode(request: DecodeRequest) -> DecodedResponse:
    try:
        result = codec.decode(request.codeword)
    except UncorrectableError as error:
        raise HTTPException(status_code=HTTPStatus.CONFLICT, detail=str(error)) from error
    return DecodedResponse(
        message=list(result.message),
        codeword=list(result.codeword),
        corrected_positions=list(result.corrected_positions),
    )
