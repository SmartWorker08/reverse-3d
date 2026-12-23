import asyncio
import json
import sys
from pathlib import Path

import pytest


def test_stdio_session_without_cad(tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    server = Path(__file__).resolve().parents[1] / "scripts/reverse_3d_mcp.py"

    async def run():
        params = mcp.StdioServerParameters(command=sys.executable, args=[str(server)], cwd=str(tmp_path))
        async with stdio_client(params) as (read, write):
            async with mcp.ClientSession(read, write) as session:
                await session.initialize()
                names = {tool.name for tool in (await session.list_tools()).tools}
                assert len(names) == 26
                assert "reverse3d_build_cad_part" in names
                response = await session.call_tool("reverse3d_list_material_presets", {})
                assert not response.isError
                assert "brushed_stainless" in json.loads(response.content[0].text)["oem_material_presets"]
                tile = await session.call_tool(
                    "reverse3d_generate_textures",
                    {"mode": "pbr_tile_set", "size": 64, "out_dir": str(tmp_path), "return_image": False},
                )
                assert not tile.isError
                assert json.loads(tile.content[0].text)["resolution_px"] == [64, 64]
                assert (tmp_path / "carbon_twill_2x2_BaseColor.png").is_file()

    asyncio.run(asyncio.wait_for(run(), timeout=60))
