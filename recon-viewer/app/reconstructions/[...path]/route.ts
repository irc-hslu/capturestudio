import fs from "node:fs/promises";
import {createReadStream} from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import {Readable} from "node:stream";
import {NextResponse} from "next/server";
import {getDataRoot, resolveDataPath} from "../../../lib/data-path";

const MIME: Record<string, string> = {
    ".ply": "model/x.ply",
    ".mp4": "video/mp4",
    ".json": "application/json",
};

export async function GET(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
    const {path: parts} = await ctx.params;
    const [session, ...restParts] = parts;
    const baseRoot = getDataRoot();
    if (!baseRoot) return NextResponse.json({error: "DATA_ROOT not set"}, {status: 500});
    if (!session || restParts.length === 0) {
        return NextResponse.json({error: "Missing session or file path"}, {status: 400});
    }
    const fileAbs = resolveDataPath(baseRoot, session, ...restParts);
    if (!fileAbs) return NextResponse.json({error: "Invalid reconstruction path"}, {status: 400});

    try {
        const stat = await fs.stat(fileAbs);
        if (!stat.isFile()) return NextResponse.json({error: "Not found"}, {status: 404});

        const etag = `"${crypto
            .createHash("sha1")
            .update(String(stat.size) + "-" + String(stat.mtimeMs))
            .digest("hex")}"`;

        const ifNoneMatch = req.headers.get("if-none-match");
        if (ifNoneMatch && ifNoneMatch.split(",").some(tag => tag.trim() === "*" || tag.trim() === etag)) {
            return new NextResponse(null, {
                status: 304,
                headers: {
                    "Cache-Control": "public, max-age=31536000, immutable",
                    ETag: etag,
                },
            });
        }

        const ext = path.extname(fileAbs).toLowerCase();
        const ct = MIME[ext] || "application/octet-stream";
        const rangeHeader = req.headers.get("range");
        let start = 0;
        let end = stat.size - 1;
        let status = 200;

        if (rangeHeader) {
            const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader);
            if (!match || stat.size === 0) {
                return new NextResponse(null, {
                    status: 416,
                    headers: {"Content-Range": `bytes */${stat.size}`},
                });
            }
            if (match[1] === "") {
                const suffixLength = Number(match[2]);
                if (!suffixLength) {
                    return new NextResponse(null, {
                        status: 416,
                        headers: {"Content-Range": `bytes */${stat.size}`},
                    });
                }
                start = Math.max(0, stat.size - suffixLength);
            } else {
                start = Number(match[1]);
                if (match[2] !== "") end = Number(match[2]);
            }
            if (start >= stat.size || start > end) {
                return new NextResponse(null, {
                    status: 416,
                    headers: {"Content-Range": `bytes */${stat.size}`},
                });
            }
            end = Math.min(end, stat.size - 1);
            status = 206;
        }

        const headers = new Headers({
            "Content-Type": ct,
            "Cache-Control": "public, max-age=31536000, immutable",
            ETag: etag,
            "Last-Modified": new Date(stat.mtimeMs).toUTCString(),
            "Accept-Ranges": "bytes",
            "Content-Length": String(end - start + 1),
        });
        if (status === 206) headers.set("Content-Range", `bytes ${start}-${end}/${stat.size}`);

        const body = stat.size === 0
            ? null
            : Readable.toWeb(createReadStream(fileAbs, {start, end})) as ReadableStream<Uint8Array>;
        return new NextResponse(body, {
            status,
            headers,
        });
    } catch {
        return NextResponse.json({error: "Not found"}, {status: 404});
    }
}
