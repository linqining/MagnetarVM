import Lake
open Lake DSL

package «magnetar-formal» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib «MagnetarFormal» where
  roots := #[`MagnetarFormal]

lean_exe «magnetar_check» where
  root := `Main
