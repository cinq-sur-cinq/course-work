"""Quick HTTP demo. Encode some text, damage it, get it back."""

from argparse import ArgumentParser

import httpx

from .codec import K

ERRORS = ((0, 0x01), (1, 0x02), (222, 0x04), (254, 0x08))


def run_demo(client: httpx.Client) -> None:
    text = "Коды Рида–Соломона исправляют ошибки."
    # the service wants 223 bytes, so fill out the rest with zeros.
    message = text.encode("utf-8").ljust(K, b"\x00")
    encoded = client.post("/encode", json={"message": list(message)})
    encoded.raise_for_status()
    codeword = encoded.json()["codeword"]

    # damage a copy so there's still a clean word to compare against.
    received = codeword.copy()
    positions = [position for position, _ in ERRORS]
    for position, magnitude in ERRORS:
        received[position] ^= magnitude

    decoded = client.post("/decode", json={"codeword": received})
    decoded.raise_for_status()
    result = decoded.json()
    recovered = bytes(result["message"])
    if (
        recovered != message
        or result["codeword"] != codeword
        or result["corrected_positions"] != positions
    ):
        raise ValueError("the service did not fully restore the original codeword")

    print(f"Длина кодового слова: {len(codeword)} байт")
    print(f"Исправленные позиции (с нуля): {result['corrected_positions']}")
    print(f"Восстановленное сообщение: {recovered.rstrip(bytes(1)).decode('utf-8')}")


def main() -> None:
    parser = ArgumentParser(description="Run an encode/corrupt/decode HTTP demonstration.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="base URL of the service")
    args = parser.parse_args()
    try:
        with httpx.Client(base_url=args.url, timeout=10.0) as client:
            run_demo(client)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        parser.exit(1, f"HTTP demonstration failed: {error}\n")


if __name__ == "__main__":
    main()
