import asyncio
from mcp.client import Client

async def main():
    async with Client("http://127.0.0.1:9876/mcp") as client:
        print([t.name for t in (await client.list_tools()).tools])

asyncio.run(main())