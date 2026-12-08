#!/usr/bin/env bash
# Builds and runs the DFF group regression tests.
#
# Every test_*.cpp in this directory is one scenario. Its first line names
# the groups to launch:
#     // dff-groups: G1 G2 G3
# Each group runs in its own process on localhost, over TCP, with a
# configuration generated on free ports. "// dff-groups: none" runs the
# program once, without the distributed runtime. A scenario passes when
# every process exits with status 0. A test that contains the line
#     // dff-asan
# is built with AddressSanitizer, for errors such as a use after free.
#
# Exit status: 0 all passed, 1 a scenario failed, 2 build or harness error.
set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 [--case NAME] [--repeat N] [--list]
  --case NAME  run only test_NAME.cpp
  --repeat N   run every scenario N times
  --list       print the scenario names and exit
Environment: FF_ROOT (FastFlow tree to test, default: this checkout),
MTCL_HOME, CEREAL_HOME (searched when unset), CXX, TEST_TIMEOUT (seconds, default 20).
EOF
}

test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$test_dir/../../.." && pwd)
ff_root=$(cd -- "${FF_ROOT:-$repo_dir}" && pwd)

selected_case=""
repeat=1
list_only=false
while (($#)); do
    case "$1" in
        --case)   [[ $# -ge 2 ]] || { usage >&2; exit 2; }; selected_case=$2; shift 2 ;;
        --repeat) [[ $# -ge 2 && $2 =~ ^[1-9][0-9]*$ ]] || { usage >&2; exit 2; }; repeat=$2; shift 2 ;;
        --list)   list_only=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

cases=()
for source in "$test_dir"/test_*.cpp; do
    [[ -e $source ]] || continue
    name=${source##*/test_}; name=${name%.cpp}
    [[ -z $selected_case || $selected_case == "$name" ]] && cases+=("$name")
done
if $list_only; then printf '%s\n' "${cases[@]}"; exit 0; fi
((${#cases[@]})) || { echo "No scenario matches '${selected_case}'." >&2; exit 2; }

find_dependency() {  # find_dependency FILE CANDIDATE... -> first candidate containing FILE
    local file=$1; shift
    for candidate in "$@"; do
        if [[ -f $candidate/$file ]]; then echo "$candidate"; return 0; fi
    done
    return 1
}
MTCL_HOME=${MTCL_HOME:-$(find_dependency include/mtcl.hpp "$ff_root/ff/distributed/MTCL" \
    "$repo_dir/../FastFlow-Python/extern/fastflow/ff/distributed/MTCL" "$repo_dir/../MTCL" "${HOME:-}/MTCL" || true)}
CEREAL_HOME=${CEREAL_HOME:-$(find_dependency include/cereal/cereal.hpp "$repo_dir/../FastFlow-Python/extern/cereal" \
    "$repo_dir/../cereal" "${HOME:-}/cereal" /usr /usr/local || true)}
[[ -f ${MTCL_HOME:-}/include/mtcl.hpp ]] || { echo "Set MTCL_HOME to an MTCL checkout (with include/mtcl.hpp)." >&2; exit 2; }
[[ -f ${CEREAL_HOME:-}/include/cereal/cereal.hpp ]] || { echo "Set CEREAL_HOME to the cereal root (with include/cereal/cereal.hpp)." >&2; exit 2; }
command -v timeout >/dev/null || { echo "GNU timeout is required." >&2; exit 2; }
((BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1))) ||
    { echo "bash 5.1 or later is required." >&2; exit 2; }

build_dir=$(mktemp -d "${TMPDIR:-/tmp}/fastflow-dff-regressions.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
# FastFlow includes "MTCL/include/mtcl.hpp": an initialized in-tree submodule
# wins, otherwise this link to MTCL_HOME resolves it.
mkdir -p "$build_dir/include"
ln -s "$(cd -- "$MTCL_HOME" && pwd)" "$build_dir/include/MTCL"
echo "FastFlow: $ff_root"
echo "MTCL: $MTCL_HOME (unless the in-tree submodule is initialized)"
echo "cereal: $CEREAL_HOME"

# In AddressSanitizer builds a use after free must fail the scenario. The
# runtime does not free everything at exit, so leak reports are disabled.
export ASAN_OPTIONS="${ASAN_OPTIONS:+$ASAN_OPTIONS:}detect_leaks=0:halt_on_error=1:abort_on_error=0:exitcode=1"

groups_of() {  # groups_of NAME -> group names, or "none"
    local first
    IFS= read -r first <"$test_dir/test_$1.cpp"
    [[ $first =~ ^//\ dff-groups:\ (.+)$ ]] || return 1
    echo "${BASH_REMATCH[1]}"
}

build() {  # build NAME
    local -a flags=(-std=c++17 -g -pthread -Wall -DDFF_EXCLUDE_MPI)
    if grep -qx '// dff-asan' "$test_dir/test_$1.cpp"; then
        flags+=(-O1 -fsanitize=address -fno-omit-frame-pointer)
    else
        flags+=(-O0)
    fi
    "${CXX:-c++}" "${flags[@]}" \
        -I"$ff_root" -I"$build_dir/include" -I"$CEREAL_HOME/include" \
        "$test_dir/test_$1.cpp" -o "$build_dir/test_$1"
}

free_ports() {  # free_ports N -> N TCP ports nobody listens on
    local count=$1 port
    local -a found=()
    while ((${#found[@]} < count)); do
        port=$((20000 + RANDOM % 40000))
        [[ " ${found[*]} " == *" $port "* ]] && continue
        (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null && continue
        found+=("$port")
    done
    echo "${found[@]}"
}

write_config() {  # write_config FILE GROUP... ; one endpoint per group
    local file=$1; shift
    local -a ports
    read -r -a ports <<<"$(free_ports $#)"
    {
        echo '{ "protocol" : "TCP", "groups" : ['
        local i
        for ((i = 1; i <= $#; ++i)); do
            printf '  { "name" : "%s", "endpoint" : "127.0.0.1:%s" }%s\n' \
                "${!i}" "${ports[i - 1]}" "$( ((i < $#)) && echo , )"
        done
        echo '] }'
    } >"$file"
}

run_scenario() {  # run_scenario NAME -> 0 pass, 1 fail, 2 harness error
    local name=$1 groups log="$build_dir/$1.log"
    groups=$(groups_of "$name") || { echo "test_$name.cpp: first line must be '// dff-groups: ...'" >&2; return 2; }
    local limit="${TEST_TIMEOUT:-20}s"
    if [[ $groups == none ]]; then
        local result=0
        timeout --kill-after=2s "$limit" "$build_dir/test_$name" >"$log" 2>&1 || result=$?
        ((result == 0)) && return 0
        sed 's/^/    /' "$log" >&2
        echo "    exit $result (124 means timeout)" >&2
        return 1
    fi

    local -a names pids
    read -r -a names <<<"$groups"
    write_config "$build_dir/$name.json" "${names[@]}"
    local group
    for group in "${names[@]}"; do
        timeout --kill-after=2s "$limit" "$build_dir/test_$name" \
            "--DFF_Config=$build_dir/$name.json" "--DFF_GName=$group" >"$log.$group" 2>&1 &
        pids+=($!)
    done
    # When a group fails the others usually wait for it until the timeout:
    # stop them at once.
    local i status=0 result pid remaining=${#pids[@]}
    while ((remaining > 0)); do
        result=0
        wait -n -p pid "${pids[@]}" || result=$?
        remaining=$((remaining - 1))
        for i in "${!pids[@]}"; do [[ ${pids[i]} == "$pid" ]] && break; done
        unset 'pids[i]'
        ((result == 0)) && continue
        if ((status == 0)); then
            status=1
            echo "    group ${names[i]}: exit $result (124 means timeout)" >&2
            sed 's/^/      /' "$log.${names[i]}" >&2
            ((${#pids[@]})) && kill -TERM "${pids[@]}" 2>/dev/null || true
        fi
    done
    return "$status"
}

# The builds take most of the time: run them in parallel.
build_pids=()
for name in "${cases[@]}"; do
    build "$name" >"$build_dir/$name.build.log" 2>&1 &
    build_pids+=($!)
done
for i in "${!cases[@]}"; do
    wait "${build_pids[i]}" && continue
    cat "$build_dir/${cases[i]}.build.log" >&2
    echo "Build of test_${cases[i]} failed." >&2
    exit 2
done

passed=0
failed=0
status=0
for ((iteration = 1; iteration <= repeat; ++iteration)); do
    for name in "${cases[@]}"; do
        echo "[$iteration/$repeat] $name"
        result=0
        run_scenario "$name" || result=$?
        if ((result == 0)); then passed=$((passed + 1)); continue; fi
        failed=$((failed + 1))
        if ((result == 2)); then status=2; elif ((status == 0)); then status=1; fi
    done
done
echo "Results: $passed passed, $failed failed."
exit "$status"
