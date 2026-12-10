import {NextResponse} from "next/server";
import fs from "node:fs/promises";
import { getDataRoot, resolveDataPath } from "../../../lib/data-path";

export async function GET(req: Request) {
    const {searchParams} = new URL(req.url);
    const session = searchParams.get("session");
    const root = searchParams.get("root");
    const cam = searchParams.get("cam");
    if (!session || !root || !cam) return NextResponse.json({error: "Missing"}, {status: 400});

    const base = getDataRoot();
    if (!base) return NextResponse.json({error: "DATA_ROOT not set"}, {status: 500});
    const dir = resolveDataPath(base, session, root, cam);
    if (!dir) return NextResponse.json({error: "Invalid session, root, or camera"}, {status: 400});
    try {
        const files = await fs.readdir(dir);
        const names = files
            .filter(f => f.endsWith(".ply"))
            .map(f => f.slice(0, -4))                   // "000123"
            .sort((a, b) => parseInt(a, 10) - parseInt(b, 10));
        return NextResponse.json({names, pad: names[0]?.length ?? 0});
    } catch (error: unknown) {
        if (error instanceof Error && "code" in error && error.code === "ENOENT") {
            return NextResponse.json({error: "Camera directory not found"}, {status: 404});
        }
        console.error("Could not list reconstruction timestamps", error);
        return NextResponse.json({error: "Could not list reconstruction timestamps"}, {status: 500});
    }
}
