{
  description = "Adbreak's web tools";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-26.11";

  outputs = { nixpkgs, ... }:
    let
      system = "aarch64-darwin";
      pkgs = nixpkgs.legacyPackages.${system};
      # Rust comes from rustup and ml/'s Python from uv, so only the web app's tools are here.
      tools = pkgs.buildEnv {
        name = "adbreak-tools";
        paths = with pkgs; [
          nodejs_26
        ];
        pathsToLink = [ "/bin" ];
      };
    in
    {
      # Just the tools, for scripts.
      packages.${system}.default = tools;

      # The same tools for work by hand: `nix develop`.
      devShells.${system}.default = pkgs.mkShellNoCC { packages = [ tools ]; };
    };
}
