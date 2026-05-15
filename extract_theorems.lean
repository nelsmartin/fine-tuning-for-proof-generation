/-
  Theorem extraction script for Lean 4 projects.

  Usage: lake env lean --run extract_theorems.lean [pp.all] Module1 Module2 ...

  Outputs a JSON array of {"name", "type", "proof_term", "module"} objects to stdout.
  Diagnostics go to stderr so they don't pollute the JSON.
-/
import Lean
open Lean

set_option maxHeartbeats 400000
set_option maxRecDepth 4096

unsafe def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)

  -- Optional first arg "pp.all" enables fully-explicit pretty-printing
  let (ppAll, moduleNames) := match args with
    | "pp.all" :: rest => (true, rest)
    | _ => (false, args)

  if moduleNames.isEmpty then
    IO.eprintln "Usage: lean --run extract_theorems.lean [pp.all] Module1 Module2 ..."
    IO.Process.exit 1

  let targetNames := moduleNames.map String.toName
  let imports := targetNames.toArray.map fun m => { module := m : Import }
  let env ← importModules imports {} 0

  -- Collect module indices for the modules we care about
  let mut targetIdxs : Array Nat := #[]
  for m in targetNames do
    match env.getModuleIdx? m with
    | some idx => targetIdxs := targetIdxs.push idx
    | none => IO.eprintln s!"Warning: module '{m}' not found in environment"

  let opts : Options :=
    if ppAll then ({} : Options).setBool `pp.all true else {}

  let ctx : Core.Context := {
    fileName := ""
    fileMap := default
    options := opts
  }

  let (results, _) ← (do
    let allConsts := env.constants.fold (init := #[]) fun acc n ci => acc.push (n, ci)
    let mut out : Array Json := #[]
    for (name, cinfo) in allConsts do
      if let .thmInfo thm := cinfo then
        if let some idx := env.getModuleIdxFor? name then
          if targetIdxs.contains idx then
            try
              let typeFmt ← Meta.MetaM.run' (Meta.ppExpr thm.type)
              let proofFmt ← Meta.MetaM.run' (Meta.ppExpr thm.value)
              let modName := env.header.moduleNames[idx.toNat]!
              out := out.push <| Json.mkObj [
                ("name", .str (toString name)),
                ("type", .str (toString typeFmt)),
                ("proof_term", .str (toString proofFmt)),
                ("module", .str (toString modName))
              ]
            catch _ => pure ()
    return out
  : CoreM _).toIO ctx { env }

  IO.println (Json.arr results).compress
