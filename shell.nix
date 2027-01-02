# Development shell for NixOS: provides python3 + uv and puts the Nix
# libstdc++ on LD_LIBRARY_PATH so PyPI wheels installed by uv (numpy,
# jax, polars) can load libstdc++.so.6. Without it, `uv run` fails on
# NixOS with "libstdc++.so.6: cannot open shared object file" even
# though the system python3 works (Nix packages carry patched RPATHs,
# wheels do not). Usage: nix-shell (or: nix develop -f shell.nix),
# then `uv run ...` as in README.
# Non-Nix systems (and CI) do not need this file.
let
  pkgs = import <nixpkgs> { };
in
pkgs.mkShell {
  packages = [
    pkgs.python313
    pkgs.uv
  ];

  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
  ];
}
