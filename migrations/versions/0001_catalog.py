"""Tenant-scoped catalog, immutable blob references and row policies."""

from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None


def upgrade():
    op.create_table(
        "lf_records",
        sa.Column("tenant", sa.String, primary_key=True),
        sa.Column("kind", sa.String, primary_key=True),
        sa.Column("id", sa.String, primary_key=True),
        sa.Column("rev", sa.Integer, nullable=False),
        sa.Column("body", sa.JSON, nullable=False),
        sa.Column("ts", sa.Float, nullable=False),
    )
    op.create_index("lf_listing", "lf_records", ["tenant", "kind", "ts"])
    if op.get_bind().dialect.name == "postgresql":
        op.execute("ALTER TABLE lf_records ENABLE ROW LEVEL SECURITY")
        op.execute("ALTER TABLE lf_records FORCE ROW LEVEL SECURITY")
        op.execute(
            "CREATE POLICY tenant_scope ON lf_records USING (tenant = current_setting('lf.tenant', true)) WITH CHECK (tenant = current_setting('lf.tenant', true))"
        )


def downgrade():
    op.drop_table("lf_records")
