import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.logging_config import configure_logging, get_logger
from backend.database import init_db
from backend.services.state_recovery import recover_interrupted_missions
from backend.routers import health, registry, recipes, missions, telemetry, agent, approvals, analysis, play, nodes

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("ASTRA backend starting (env=%s, autonomy=%s)", settings.env, settings.autonomy_mode)
    await init_db()
    recovered = await recover_interrupted_missions()
    restart_ids = recovered.get("restart") or []
    resume_ids = recovered.get("resume") or []
    unreachable_ids = recovered.get("unreachable") or []
    if restart_ids or resume_ids or unreachable_ids:
        logger.info(
            "State recovery: acted on %d mission(s) (%d restart, %d resume, %d unreachable).",
            len(restart_ids) + len(resume_ids) + len(unreachable_ids),
            len(restart_ids), len(resume_ids), len(unreachable_ids),
        )
        for mission_id in restart_ids:
            loop = agent._build_loop()
            task = asyncio.create_task(loop.run(mission_id))
            agent.register_loop_task(mission_id, loop, task)
            logger.info("State recovery: auto-restarted loop for mission=%s", mission_id)
        for mission_id in resume_ids:
            loop = agent._build_loop()
            task = asyncio.create_task(loop.run(mission_id, resume_existing_sandbox=True))
            agent.register_loop_task(mission_id, loop, task)
            logger.info("State recovery: reattached loop for mission=%s", mission_id)
        for mission_id in unreachable_ids:
            logger.warning(
                "State recovery: sandbox_host_unreachable mission=%s — left RUNNING; "
                "resume manually when Mini is reachable",
                mission_id,
            )
    yield
    # Cancel all running mission loops so shutdown doesn't block indefinitely
    tasks = list(agent._running_tasks.values())
    if tasks:
        logger.info("ASTRA backend shutting down — cancelling %d mission task(s).", len(tasks))
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    logger.info("ASTRA backend shutting down.")


app = FastAPI(
    title="ASTRA API",
    description="Autonomous Strategic Training Agent — backend orchestration layer",
    version="0.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(registry.router)
app.include_router(recipes.router)
app.include_router(missions.router)
app.include_router(telemetry.router)
app.include_router(agent.router)
app.include_router(approvals.router)
app.include_router(analysis.router)
app.include_router(play.router)
app.include_router(nodes.router)


@app.get("/")
async def root():
    return {"name": "ASTRA", "version": "0.4.0", "docs": "/docs"}
