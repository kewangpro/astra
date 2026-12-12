from __future__ import annotations

import os
import uuid
from unittest.mock import patch, MagicMock, AsyncMock

# Guard against macOS OpenBLAS/OpenMP native aborts when Torch + NumPy coexist.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Keep Matplotlib (imported transitively by stable_baselines3) from rebuilding
# its font cache into an ephemeral temp dir on every sandboxed / CI pytest run
# when ~/.matplotlib is not writable (~15s penalty on first SB3 import).
if "MPLCONFIGDIR" not in os.environ:
    _default_mpl = os.path.expanduser("~/.matplotlib")
    if not (os.path.isdir(_default_mpl) and os.access(_default_mpl, os.W_OK)):
        _mpl_cache = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", ".pytest_cache", "matplotlib")
        )
        os.makedirs(_mpl_cache, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = _mpl_cache

try:
    import accelerate
    import accelerate.big_modeling
except ImportError:
    pass

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.pool import StaticPool

import backend.models  # noqa: F401 — registers all ORM models with Base.metadata
from backend.database import Base
from backend.models.mission import Mission, MissionStatus
from backend.config import settings


@pytest.fixture(scope="session", autouse=True)
def _ensure_ensemble_product_recipes():
    """Point tests at the Ensemble astra_recipes pack when present.

    Product YAML no longer ships in Astra ``recipes/``. Local ``.env`` usually
    sets ``ASTRA_PRODUCT_RECIPES``; CI / bare checkouts get a sibling-path fallback.
    """
    if (settings.product_recipes or "").strip():
        return
    pack = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "ensemble", "astra_recipes")
    )
    if os.path.isdir(pack):
        settings.product_recipes = f"ensemble:{pack}"


@pytest.fixture(scope="session", autouse=True)
def _isolate_chroma_path(tmp_path_factory):
    """Redirect ChromaDB vector stores away from live ./data/chroma_db during tests."""
    from backend.services import recipe_library, vector_memory

    orig = settings.chroma_path
    settings.chroma_path = str(tmp_path_factory.mktemp("chroma_db"))
    vector_memory._client = None
    recipe_library._client = None
    yield
    vector_memory._client = None
    recipe_library._client = None
    settings.chroma_path = orig


@pytest_asyncio.fixture
async def db_engine():
    """Fresh in-memory SQLite engine per test."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine):
    """Per-test async session against the in-memory engine."""
    maker = async_sessionmaker(db_engine, expire_on_commit=False, class_=AsyncSession)
    async with maker() as session:
        yield session


@pytest.fixture
def patch_db(db_engine, monkeypatch, tmp_path):
    """Replace AsyncSessionLocal in all modules with a test session maker.
    Also redirects data_path to a temp directory so no files land in the real
    data/ folder and are automatically cleaned up after each test."""
    maker = async_sessionmaker(db_engine, expire_on_commit=False, class_=AsyncSession)
    monkeypatch.setattr("backend.database.AsyncSessionLocal", maker)
    monkeypatch.setattr("backend.loop.state_machine.AsyncSessionLocal", maker)
    monkeypatch.setattr("backend.services.evolution.AsyncSessionLocal", maker)

    # Redirect all file I/O to a per-test temp directory
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))

    # Stub file-writing services to avoid unnecessary I/O in tests
    monkeypatch.setattr("backend.services.session_summary.write_session_summary", lambda *a, **kw: None)
    monkeypatch.setattr("backend.services.mission_state.update", lambda *a, **kw: {})
    monkeypatch.setattr("backend.services.preflight.PreflightChecker.run",
                        lambda self, *a, **kw: type("R", (), {"passed": True, "summary": lambda s: "4/4 checks passed"})())

    return maker


@pytest_asyncio.fixture
async def test_mission(db_session):
    """A PENDING mission seeded in the test DB."""
    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Train a Snake RL agent",
        task_type="rl",
        target_metric={"mean_reward": 100.0},
        autonomy_mode="full_autonomy",
        status=MissionStatus.PENDING.value,
        current_iteration=0,
    )
    db_session.add(mission)
    await db_session.commit()
    return mission
