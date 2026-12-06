"""Optional real PostgreSQL + S3 protocol test using pgserver binaries and Moto."""

import os, pathlib, subprocess, sys, tempfile, time, shutil
import httpx, psycopg, boto3
from importlib.util import find_spec


def main():
    root = pathlib.Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as d:
        pg = pathlib.Path(find_spec("pgserver").origin).parent / "pginstall" / "bin"
        db = pathlib.Path(d) / "pg"
        subprocess.run(
            [
                pg / "initdb",
                "-D",
                db,
                "-A",
                "trust",
                "-U",
                "bootstrap",
                "--no-locale",
                "-E",
                "UTF8",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        server = subprocess.Popen(
            [
                pg / "postgres",
                "-D",
                db,
                "-p",
                "15432",
                "-h",
                "127.0.0.1",
                "-c",
                "unix_socket_directories=",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        moto = subprocess.Popen(
            [
                pathlib.Path(sys.executable).parent / "moto_server",
                "-H",
                "127.0.0.1",
                "-p",
                "15999",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for i in range(100):
                try:
                    with psycopg.connect(
                        "postgresql://bootstrap@127.0.0.1:15432/postgres",
                        autocommit=True,
                    ) as c:
                        c.execute("CREATE ROLE lf LOGIN NOSUPERUSER NOBYPASSRLS")
                        c.execute("GRANT CREATE, USAGE ON SCHEMA public TO lf")
                    break
                except psycopg.OperationalError:
                    time.sleep(0.1)
            env = {
                **os.environ,
                "LF_DATA": d + "/local",
                "DATABASE_URL": "postgresql+psycopg://lf@127.0.0.1:15432/postgres",
                "LF_TEST_INITIALIZED": "1",
                "LF_S3_URL": "http://127.0.0.1:15999",
                "LF_BUCKET": "lf-integration",
                "AWS_ACCESS_KEY_ID": "testing",
                "AWS_SECRET_ACCESS_KEY": "testing",
                "AWS_DEFAULT_REGION": "us-east-1",
                "no_proxy": "127.0.0.1,localhost",
                "NO_PROXY": "127.0.0.1,localhost",
            }
            for i in range(100):
                try:
                    if httpx.get(env["LF_S3_URL"], trust_env=False).status_code < 500:
                        break
                except httpx.RequestError:
                    time.sleep(0.1)
            subprocess.run(
                [sys.executable, "-m", "scripts.init_bucket"],
                env=env,
                check=True,
                cwd=root,
            )
            subprocess.run(
                [
                    str(pathlib.Path(sys.executable).parent / "alembic"),
                    "upgrade",
                    "head",
                ],
                env=env,
                check=True,
                cwd=root,
            )
            subprocess.run(
                [sys.executable, "tests/integration.py"], env=env, check=True, cwd=root
            )
            with psycopg.connect("postgresql://lf@127.0.0.1:15432/postgres") as c:
                assert c.execute("SELECT count(*) FROM lf_records").fetchone()[0] == 0
                c.execute("SELECT set_config('lf.tenant','demo',true)")
                assert c.execute("SELECT count(*) FROM lf_records").fetchone()[0] > 0
            print(
                "PASS PostgreSQL transactions, forced RLS, Alembic migration, S3-compatible blob IO (Moto)."
            )
        finally:
            for p in (server, moto):
                p.terminate()
                p.wait(timeout=15)


if __name__ == "__main__":
    main()
