"""The same thing with the official MCP Python SDK (what real MCP clients and agent frameworks use).

    pip install "mcp>=1.9,<2"   # Python 3.10 or newer; this script uses the 1.x client API
    RAG_TOKEN=<access token> python example_sdk.py

It lists the tools and calls two of them. Any MCP-capable framework (LangChain / LangGraph MCP adapters, the OpenAI
Agents SDK, the Anthropic SDK's MCP connector, ...) connects the same way: URL + `Authorization: Bearer` header.
"""
import asyncio
import json
import os

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

URL = os.environ.get('RAG_MCP_URL', 'http://localhost:8001/mcp/')
HEADERS = {'Authorization': f'Bearer {os.environ["RAG_TOKEN"]}'}


async def main():
    async with streamablehttp_client(URL, headers=HEADERS) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = (await session.list_tools()).tools
            print(f'{len(tools)} tools:', ', '.join(t.name for t in tools))

            result = await session.call_tool('list_instances', {})
            instances = json.loads(result.content[0].text)['data']
            print('Instances:', [i['name'] for i in instances])

            if instances:
                answer = await session.call_tool('ask', {'instance': instances[0]['id'], 'question': 'What is this about?'})
                print(json.loads(answer.content[0].text)['data']['message']['content'])


asyncio.run(main())
