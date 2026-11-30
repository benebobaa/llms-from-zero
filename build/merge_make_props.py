#!/usr/bin/env python3
"""Resolve a merge conflict in data/make-props.py by keeping every chapter's builders.

Every chapter branch appends its own build_* functions (and sometimes helpers/constants) to
data/make-props.py, so parallel branches always conflict there. Usage, during a conflicted merge:

    python3 build/merge_make_props.py <their-branch>

Takes HEAD's file, adds every top-level function and constant that exists only in the branch,
renames a branch helper whose name clashes with a different HEAD definition (name + "_<n>") and
rewrites the branch's new functions to use the renamed helper, and appends the branch's new
build_* calls to main(). Then run `python3 data/make-props.py` and check every props file is
unchanged against both parents before committing.
"""
import ast
import subprocess
import sys

REL = "data/make-props.py"


def show(ref):
    return subprocess.run(["git", "show", f"{ref}:{REL}"], capture_output=True, text=True, check=True).stdout


def top(src):
    tree = ast.parse(src)
    funcs = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    consts = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            consts[n.targets[0].id] = ast.get_source_segment(src, n)
    imports = [ast.get_source_segment(src, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [c.func.id for c in ast.walk(main) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
    return funcs, consts, imports, calls


def main():
    branch = sys.argv[1]
    ours, theirs = show("HEAD"), show(branch)
    fo, co, io, _ = top(ours)
    ft, ct, it, calls_t = top(theirs)
    renames = {}
    for name, body in ft.items():
        if name in fo and fo[name] != body and name != "main":
            renames[name] = f"{name}_{branch.split('/')[-1].replace('-', '_')}"
    new_funcs = [n for n in ft if n not in fo and n != "main"] + list(renames)
    blocks = []
    for n in new_funcs:
        body = ft[n]
        if n in renames:
            body = body.replace(f"def {n}(", f"def {renames[n]}(", 1)
        for old, new in renames.items():
            if n not in renames or old != n:
                body = body.replace(f"{old}(", f"{new}(")
        blocks.append(body)
    new_consts = [ct[k] for k in ct if k not in co]
    merged = ours
    for imp in it:
        if imp not in merged:
            j = merged.index("\n\n", merged.index("import"))
            merged = merged[:j] + "\n" + imp + merged[j:]
    i = merged.index("\ndef main(")
    merged = merged[:i] + "\n\n" + "\n\n\n".join(new_consts + blocks) + "\n\n" + merged[i:]
    new_calls = [c for c in calls_t if c.startswith("build_") and c in new_funcs and f"{c}()" not in ours]
    anchor = merged.rindex("        build_")
    eol = merged.index("\n", anchor)
    merged = merged[:eol + 1] + "".join(f"        {c}(),\n" for c in new_calls) + merged[eol + 1:]
    ast.parse(merged)
    open(REL, "w").write(merged)
    print(f"added functions {new_funcs}, constants {[k for k in ct if k not in co]}, renamed {renames}, calls {new_calls}")


if __name__ == "__main__":
    main()
