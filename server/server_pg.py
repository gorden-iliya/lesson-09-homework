"""
Run the SAME MCP server (server.py, unchanged) on pgvector instead of FAISS.

    python server_pg.py        # serves http://127.0.0.1:9876/mcp, like server.py

server.py does `import rag`. Here we register rag_pg under that name first, then
run server.py as if it were launched directly. No line of server.py or rag.py
changes; the agent on the other side can't tell the difference.
"""
import runpy
import sys

import rag_pg

sys.modules["rag"] = rag_pg
runpy.run_path("server.py", run_name="__main__")
