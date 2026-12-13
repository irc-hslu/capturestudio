import fs from "node:fs";
import path from "node:path";

export function getDataRoot(): string | null {
    const root = process.env.DATA_ROOT?.trim();
    return root ? path.resolve(root) : null;
}

export function resolveDataPath(root: string, ...segments: string[]): string | null {
    if (segments.some(segment =>
        !segment || segment === "." || segment === ".." ||
        segment.includes("/") || segment.includes("\\") || segment.includes("\0")
    )) {
        return null;
    }

    const resolvedRoot = path.resolve(root);
    const [session, ...rest] = segments;
    const reconstructionDir = path.join(resolvedRoot, session, "reconstruction");
    const sessionDir = fs.existsSync(reconstructionDir) ? reconstructionDir : path.join(resolvedRoot, session);
    const resolvedPath = path.resolve(sessionDir, ...rest);
    const relativePath = path.relative(resolvedRoot, resolvedPath);
    if (
        !relativePath ||
        relativePath === ".." ||
        relativePath.startsWith(`..${path.sep}`) ||
        path.isAbsolute(relativePath)
    ) {
        return null;
    }
    return resolvedPath;
}
