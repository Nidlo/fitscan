"""drop the unused avatars table

No code path ever wrote to `avatars` and the routes that read it are gone.
The upgrade refuses to run if the table holds rows, so a deployment that
somehow stored avatars loses nothing silently.

Revision ID: b7c2e91d4a10
Revises: aee44d483240
Create Date: 2026-12-10 14:30:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "b7c2e91d4a10"
down_revision: Union[str, Sequence[str], None] = "aee44d483240"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table("avatars"):
        return
    rows = bind.execute(sa.text("SELECT COUNT(*) FROM avatars")).scalar_one()
    if rows:
        raise RuntimeError(
            f"avatars holds {rows} row(s); export or delete them before "
            "running this migration."
        )
    op.drop_table("avatars")


def downgrade() -> None:
    op.create_table(
        "avatars",
        sa.Column("avatar_id", sa.String(length=36), nullable=False),
        sa.Column("gender_profile", sa.String(length=20), nullable=False),
        sa.Column("height_cm", sa.Float(), nullable=True),
        sa.Column("measurements", sa.Text(), nullable=False),
        sa.Column("betas", sa.Text(), nullable=False),
        sa.Column("thetas", sa.Text(), nullable=False),
        sa.Column("glb_path", sa.String(length=512), nullable=False),
        sa.Column("obj_path", sa.String(length=512), nullable=True),
        sa.Column("thumbnail_path", sa.String(length=512), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("avatar_id"),
    )
