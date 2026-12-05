"""Start the API:  python -m creditscope.api   (127.0.0.1:8000 unless API_HOST / API_PORT are set)."""

import logging

import uvicorn

from creditscope.api.config import Settings


def main() -> None:
    s = Settings()
    logging.basicConfig(level=s.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # access_log=False: our own middleware logs method, path, status and duration only.
    uvicorn.run("creditscope.api.main:app", host=s.api_host, port=s.api_port,
                log_level=s.log_level.lower(), access_log=False)


if __name__ == "__main__":
    main()
