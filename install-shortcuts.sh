#!/usr/bin/env bash
# Installs the GNOME keyboard shortcuts of the installation. They work whatever
# has the keyboard focus, so Ctrl+Q no longer just closes a window:
#
#   Ctrl+R  reload.sh    starts the mirror, or restarts it if it is running
#   Ctrl+Q  shutdown.sh  stops the mirror and switches the computer off
#
# Both scripts drive transformirror.service (install-local.sh) and need the
# polkit rule that lets this user do that without a password (install-polkit.sh).
# Run this as the desktop user, inside the desktop session or over ssh.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHEMA=org.gnome.settings-daemon.plugins.media-keys
BASE=/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings

export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"

# install NAME BINDING COMMAND. Reuses the shortcut that already has this binding.
install() {
  local name="$1" binding="$2" command="$3" paths path="" list="" other
  paths="$(gsettings get "$SCHEMA" custom-keybindings | grep -o "/org[^']*" || true)"
  for other in $paths; do
    list+="'$other', "
    if [ "$(gsettings get "$SCHEMA.custom-keybinding:$other" binding)" = "'$binding'" ]; then
      path="$other"
    fi
  done
  if [ -z "$path" ]; then
    path="$BASE/transformirror-${name,,}/"
    gsettings set "$SCHEMA" custom-keybindings "[${list}'$path']"
  fi
  gsettings set "$SCHEMA.custom-keybinding:$path" name "$name"
  gsettings set "$SCHEMA.custom-keybinding:$path" binding "$binding"
  gsettings set "$SCHEMA.custom-keybinding:$path" command "$command"
  echo "$binding  $name  $command"
}

install Reload '<Control>r' "$ROOT_DIR/reload.sh"
install Shutdown '<Control>q' "$ROOT_DIR/shutdown.sh"
