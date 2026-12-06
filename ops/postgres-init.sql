CREATE ROLE logicfoundry LOGIN PASSWORD 'local-app-only' NOSUPERUSER NOBYPASSRLS;
GRANT CONNECT ON DATABASE logicfoundry TO logicfoundry;
GRANT USAGE, CREATE ON SCHEMA public TO logicfoundry;

