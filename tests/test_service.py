import asyncio

import httpx
import pytest

from reed_solomon.service import app


def request(method, path, **kwargs):
    async def call():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(call())


@pytest.mark.parametrize("path, payload", [("/encode", "message"), ("/decode", "codeword")])
def test_openapi_declares_request_body(path, payload):
    schema = request("GET", "/openapi.json").json()
    model_ref = schema["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    model = schema["components"]["schemas"][model_ref.rsplit("/", 1)[-1]]
    assert model["required"] == [payload]


def test_health_and_unknown_route():
    health = request("GET", "/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    missing = request("GET", "/unknown")
    assert missing.status_code == 404
    assert missing.json() == {"detail": "Not Found"}


def test_http_encode_and_decode_at_correction_limit():
    message = list(range(223))
    encoded = request("POST", "/encode", json={"message": message, "n": 255, "k": 223, "m": 8})
    assert encoded.status_code == 200
    codeword = encoded.json()["codeword"]
    assert len(codeword) == 255
    assert codeword[:223] == message

    positions = [0, 3, 5, 6, 12, 35, 54, 80, 107, 120, 157, 184, 222, 223, 240, 254]
    received = codeword.copy()
    for position in positions:
        received[position] ^= 0xA5

    decoded = request("POST", "/decode", json={"codeword": received})
    assert decoded.status_code == 200
    assert decoded.json() == {"message": message, "codeword": codeword, "corrected_positions": positions}


def test_http_decode_clean_codeword():
    decoded = request("POST", "/decode", json={"codeword": [0] * 255})
    assert decoded.status_code == 200
    assert decoded.json() == {"message": [0] * 223, "codeword": [0] * 255, "corrected_positions": []}


def test_http_uncorrectable_errors_return_409():
    encoded = request("POST", "/encode", json={"message": list(range(223))})
    assert encoded.status_code == 200
    received = encoded.json()["codeword"]
    for position in range(17):
        received[position] ^= position + 1
    response = request("POST", "/decode", json={"codeword": received})
    assert response.status_code == 409
    assert "cannot be corrected within 16 symbol errors" in response.json()["detail"]


@pytest.mark.parametrize("path, field, size", [("/encode", "message", 223), ("/decode", "codeword", 255)])
@pytest.mark.parametrize("delta", [-1, 1])
def test_wrong_lengths_return_422(path, field, size, delta):
    response = request("POST", path, json={field: [0] * (size + delta)})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize("path, field, size", [("/encode", "message", 223), ("/decode", "codeword", 255)])
@pytest.mark.parametrize("bad_symbol", [-1, 256, "1", True, 1.0, None])
def test_invalid_symbols_return_422(path, field, size, bad_symbol):
    response = request("POST", path, json={field: [0] * (size - 1) + [bad_symbol]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field, size - 1]


@pytest.mark.parametrize("path, field, size", [("/encode", "message", 223), ("/decode", "codeword", 255)])
@pytest.mark.parametrize("parameter, value", [("n", 254), ("k", 224), ("m", 7), ("n", 255.0), ("m", "8")])
def test_invalid_parameters_return_422(path, field, size, parameter, value):
    response = request("POST", path, json={field: [0] * size, parameter: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", parameter]


def test_missing_payload_and_malformed_json_return_422():
    missing = request("POST", "/encode", json={})
    malformed = request("POST", "/decode", content="{", headers={"Content-Type": "application/json"})
    for response in (missing, malformed):
        assert response.status_code == 422
        assert response.json()["detail"][0]["msg"]


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_return_a_serializable_422(token):
    body = '{"message":[' + '0,' * 222 + token + ']}'
    response = request("POST", "/encode", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "message", 222]
