"""Main FastAPI application with lifespan management."""

import asyncio
import logging
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI
import uvicorn

from gipstt.config import load_settings
from gipstt.utils.logging import setup_logging
from gipstt.api.routes import router
from gipstt.session.port_pool import PortPool
from gipstt.session.manager import SessionManager
from gipstt.inference.silero_vad import SileroVAD
from gipstt.inference.gipformer_engine import GipformerEngine
from gipstt.callback.client import CallbackClient

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown."""
    config = app.state.config

    logger.info("Starting GipSTT server...")

    # Initialize port pool
    start_port, end_port = config.rtp.port_range
    port_pool = PortPool(start=start_port, end=end_port)
    logger.info(f"Port pool initialized: {start_port}-{end_port}")

    # Download and load Gipformer model
    logger.info(f"Loading model from {config.model.hf_repo}...")
    model_dir = Path(config.model.cache_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Download model files from HuggingFace
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(
        repo_id=config.model.hf_repo,
        cache_dir=str(model_dir),
        allow_patterns=["*.onnx", "tokens.txt"],
    )
    logger.info(f"Model downloaded to {model_path}")

    # Locate model files (find the non-int8 versions)
    model_path_obj = Path(model_path)
    encoder_files = list(model_path_obj.glob("encoder-*.onnx"))
    decoder_files = list(model_path_obj.glob("decoder-*.onnx"))
    joiner_files = list(model_path_obj.glob("joiner-*.onnx"))

    # Filter out int8 quantized versions, prefer full precision
    encoder_path = str([f for f in encoder_files if "int8" not in f.name][0])
    decoder_path = str([f for f in decoder_files if "int8" not in f.name][0])
    joiner_path = str([f for f in joiner_files if "int8" not in f.name][0])
    tokens_path = str(model_path_obj / "tokens.txt")

    # Initialize inference engine
    engine = GipformerEngine(
        encoder_path=encoder_path,
        decoder_path=decoder_path,
        joiner_path=joiner_path,
        tokens_path=tokens_path,
        num_recognizers=config.inference.thread_pool_size,
        sample_rate=16000,
    )
    logger.info("Gipformer engine initialized")

    # Initialize VAD
    silence_frames = int(config.vad.silence_threshold_ms / 32)  # 32ms per frame
    vad = SileroVAD(
        speech_threshold=config.vad.speech_prob_threshold,
        silence_frames=silence_frames,
        model_path=None,  # Auto-download
    )
    logger.info("Silero VAD initialized")

    # Initialize callback client (placeholder URL, actual URL comes from session request)
    callback_client = CallbackClient(
        callback_url="http://placeholder",  # Will be overridden per session
        timeout_seconds=config.callback.timeout_seconds,
        retries=config.callback.retries,
        signing_secret=(
            config.callback.signing_secret.get_secret_value()
            if config.callback.signing_secret
            else None
        ),
    )

    # Initialize thread pool executor
    executor = ThreadPoolExecutor(
        max_workers=config.inference.thread_pool_size,
        thread_name_prefix="gipformer-",
    )

    # Initialize session manager
    session_manager = SessionManager(
        port_pool=port_pool,
        vad=vad,
        engine=engine,
        callback_client=callback_client,
        executor=executor,
        config=config,
    )

    # Store in app state
    app.state.port_pool = port_pool
    app.state.engine = engine
    app.state.vad = vad
    app.state.callback_client = callback_client
    app.state.executor = executor
    app.state.session_manager = session_manager

    logger.info("GipSTT server ready")

    yield

    # Shutdown
    logger.info("Shutting down GipSTT server...")

    # Stop all sessions
    for (call_id, speaker) in list(session_manager.sessions.keys()):
        await session_manager.stop_session(call_id, speaker)

    # Shutdown executor
    executor.shutdown(wait=True)

    logger.info("GipSTT server stopped")


def create_app(config_file: str = "config.yaml") -> FastAPI:
    """Create FastAPI application with lifespan management.

    Args:
        config_file: Path to YAML configuration file

    Returns:
        Configured FastAPI application
    """
    # Load config
    config = load_settings(config_file)

    # Setup logging
    setup_logging(config.logging)

    # Create app
    app = FastAPI(
        title="GipSTT Server",
        description="Real-time Vietnamese Speech-to-Text for Asterisk PBX",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Store config in app state
    app.state.config = config

    # Include routes
    app.include_router(router)

    return app


def main():
    """Main entrypoint for running the server."""
    app = create_app()
    config = app.state.config

    uvicorn.run(
        app,
        host=config.http.host,
        port=config.http.port,
        log_config=None,  # Use our custom logging
    )


if __name__ == "__main__":
    main()
