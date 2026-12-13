#!/bin/zsh
# install.sh: build and install the adbreak CLI, then sign it so macOS privacy grants survive the next install.
#
# macOS ties a Files & Folders grant (Network Volumes, for a media store on a NAS) to the binary's signature.
# `cargo install` leaves an ad-hoc signature that changes with every build, so each install loses the grant and
# reads from the network volume hang instead of failing. Signed with a development identity and a fixed identifier,
# the grant follows the identity and identifier instead.
#
#   ADBREAK_SIGN_IDENTITY  codesign identity (name or SHA-1); default: the first "Apple Development" identity
#   ADBREAK_SIGN_ID        code-signing identifier; default: adbreak. Keep it the same between installs.
#
# Extra arguments go to `cargo install` (e.g. --locked). Without an identity the binary stays ad-hoc signed.
set -eu
repo=${0:A:h:h}

cargo install --path $repo/rust/crates/adbreak-cli "$@"
bin=${CARGO_INSTALL_ROOT:-${CARGO_HOME:-$HOME/.cargo}}/bin/adbreak

identity=${ADBREAK_SIGN_IDENTITY:-$(security find-identity -v -p codesigning 2>/dev/null \
  | awk '/"Apple Development/ { print $2; exit }')}
if [ -z "$identity" ]; then
  echo "install.sh: no Apple Development identity found; $bin stays ad-hoc signed (grants won't survive reinstalls)" >&2
  exit 0
fi
codesign --force --sign "$identity" --identifier "${ADBREAK_SIGN_ID:-adbreak}" --options runtime $bin
codesign --verify --strict $bin
echo "install.sh: signed $bin as ${ADBREAK_SIGN_ID:-adbreak}"
