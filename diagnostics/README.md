# Diagnostics (Placeholder)

Upcoming visualization scripts (loss-surface slices, physics vs. data gradient norms, cosine similarity, Hessian/Fisher spectra) will live here.

They can import the core components directly without touching training code:
- `configs.PINNConfig`
- `test_cases.build_dynamics`
- `models.ManipulatorPINN`
- `training.losses.compute_data_loss`, `compute_physics_loss`, `compute_total_loss`
- Saved checkpoints (`init.pt`, `mid.pt`, `final.pt`) and `history.json` in `outputs/<dynamics_name>/`
