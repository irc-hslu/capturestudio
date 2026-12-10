import {NextResponse} from "next/server";
import fs from "node:fs/promises";
import { getDataRoot, resolveDataPath } from "../../../lib/data-path";

export async function GET(req: Request) {
    const {searchParams} = new URL(req.url);
    const session = searchParams.get("session");
    const root = searchParams.get("root"); // e.g. "pcd_bilateral_temporal"
    if (!session || !root) return NextResponse.json({error: "Missing session or root"}, {status: 400});

    const base = getDataRoot();
    if (!base) return NextResponse.json({error: "DATA_ROOT not set"}, {status: 500});

    const dir = resolveDataPath(base, session, root);
    if (!dir) return NextResponse.json({error: "Invalid session or root"}, {status: 400});
    try {
        const entries = await fs.readdir(dir, {withFileTypes: true});
        const cams = entries
            .filter(e => e.isDirectory() && /^cam/i.test(e.name))
            .map(e => e.name)
            .sort();
        return NextResponse.json({cams});
    } catch (error: unknown) {
        if (error instanceof Error && "code" in error && error.code === "ENOENT") {
            return NextResponse.json({error: "Reconstruction directory not found"}, {status: 404});
        }
        console.error("Could not list reconstruction cameras", error);
        return NextResponse.json({error: "Could not list reconstruction cameras"}, {status: 500});
    }
}
