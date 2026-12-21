# Moving from 0.9.1 to 0.9.2

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| `Sequential.parameters()` / `named_parameters()` returned copies; an optimizer given them changed nothing in the model | they name the model's own parameters: an optimizer given them (`optim.Adam(model.parameters())`) updates the model at each `step`; iterating them yields read-only copies | nothing for PyTorch-style code, which now trains the model; code that stepped the copies and loaded them back with `load_state_dict` can drop the load; code that writes into the iterated arrays copies them first (`a.copy()`) |
| a writable copy from `parameters()` given to an optimizer as an array was stepped | an array the optimizer writes in place that is read-only raises `ValueError` | give the optimizer `model.parameters()` itself |
| `parameters()` / `named_parameters()` took no arguments | `parameters(recurse=True)`, `named_parameters(prefix='', recurse=True, remove_duplicate=True)` as PyTorch | nothing |
| C and other languages: an optimizer's `bind_params` took arrays only | `bind_params(module=model)` binds it to a Sequential's own parameters | use `module=` where the model's weights are to be trained |
| `Sequential.compile(ignore_index=None)` (None meant -100) | `compile(ignore_index=-100)`, PyTorch's default; None still reads as -100 | nothing |
| `Sequential.compile(weight=...)` was an unknown keyword | `weight=` is accepted by name and raises `NotImplementedError` | leave it out, or train with the Session's `cross_entropy`, which takes per-class weights |
