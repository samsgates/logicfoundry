from alembic import context
from logicfoundry.storage import engine, meta

with engine.begin() as c:
    context.configure(connection=c, target_metadata=meta)
    with context.begin_transaction():
        context.run_migrations()
