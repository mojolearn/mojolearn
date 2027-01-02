# Changelog

All notable changes to Mojolearn are recorded here, newest first, in the style of Keep a Changelog.

## 0.9.2 (unreleased)

### Arrays on a GPU

- **Estimators and functions read a PyTorch, CuPy, JAX or MAX array on a CUDA or ROCm GPU where it lies**, and answer on that GPU:
  `GridSearchCV(Ridge(), grid).fit(X, y)` on `cuda` tensors makes its folds, fits and scores there. Before, the array was copied to
  host memory at every call. An operation that reads host arrays still copies each once. An array on another GPU than GPU zero, and any GPU
  array given to a CPU installation, is now refused before anything is copied; give `x.cpu()`.

### Models written as equations

- **`integrate.EquationSystem`** holds a model as named states, parameters, variables and equations, `system.equations(D(x) == v, m * D(v) == -k * x)` or
  the same as texts, which every language may write. Models are put together from components (`component`, `connect`): connected voltages are equal,
  connected currents sum to 0. `structure()` and `describe()` say what the equations determine, in which order, and in words what is missing.
- **`EquationSystem.compile()`** checks the units, solves for what can be solved for, and answers an `EquationModel`: its program for
  `integrate.solve_ivp` or `dae.solve_dae`, with `y0`, `args` and `mass`, and by `jac_sparsity()` the sparse structure for a stiff method. The
  parameters are the program's `args`, so a fit, a sensitivity and a gradient need nothing more; nothing is divided by a parameter that may become 0
  while the equations still have a solution.
- **Systems of an index above 1** (a pendulum in x and y, a mechanism's loop, a voltage given across a capacitor) compile too: `structure()` says how
  often each equation has to be differentiated, by Pantelides' algorithm, and `compile(index_reduction=)` makes a system of index 1 by dummy
  derivatives, which keep every constraint, by Baumgarte's stabilization (`alpha`, `beta`) or by projection onto the constraints. `fixed` names the
  starting values that hold, and the others are found so that the hidden constraints hold too. `initial_names` and `initial` start from another state.
- **`EquationModel.fit(t, y, observed, free)`** estimates a compiled model's parameters, and the starting values that are named, from observations of
  named states, variables or expressions: bounds, starting guesses, fixed values and units by name, `'k [kN/m]'` converted to the declared unit. It
  answers the values, their standard errors and their covariance in the declared units, by multiple shooting or by least squares. In a recording
  Session the values carry gradients to the observations and their errors.
- **`EquationModel.identifiability`** says by name which parameters the observations determine, which combinations of them move nothing, and between
  which bounds each lies; `fit(identifiability=True)` answers it with the fit.
- **`EquationModel.design`** chooses, among candidate times and named quantities, the observations that would tell most about the parameters, by the
  information at their values or by the expected gain over samples of them.
- **`EquationModel.to_program(free=, fixed=, observed=)`** writes the program of the parameters you name alone, for any solver, fit or Session.
- **`EquationSystem.dimensions()`** reports the physical dimension of both sides of every equation, everything that does not fit, and for a name without a
  unit the one that the equations leave it.
- **`EquationSystem.conserved()`** finds the linear quantities that the equations keep, a reaction's sums or the momentum of bodies, in whole numbers;
  `conserve(name, expression)` declares any other, and the equations say whether they keep it. `compile(conserved=True)` writes them all as a program.
- **`integrate.invariant_drift`** follows conserved quantities along the answer of any solver: their values, how far each has moved, and with `tol` a refusal that
  names the quantity and the time. It takes a program (the energy given to `mechanics.solve_hamiltonian` as it stands), weights (a reaction network's conservation
  laws) or fields on a grid, sums in float64, and has gradients.

### Branches and bifurcations

- **`integrate.continuation`** follows the equilibria or the periodic orbits of `dy/dt = f(y, args)` as a parameter moves, past folds, by
  pseudo-arclength with a step that adapts, many branches at once. It counts the unstable directions of each point, and apart from them those that
  the rounding leaves undecided, and finds folds, Hopf points, branch
  points and period doublings, with the normal form's coefficient of the first two and the direction in which another branch leaves, which
  `tangent0` takes. `kind='fold'` and `kind='hopf'` follow such a point in two parameters, and `solver='krylov'` a large state without a matrix.
- **`integrate.bifurcation_point`** finds a fold or a Hopf point near a guess and how it moves with the other numbers of `args`. In a recording
  Session its place and period carry gradients.

### Partial differential equations of your own

- **`pde.method_of_lines`** makes an equation `u_t = program(t, terms, args) - div flux` on a grid of one, two or three axes into the right-hand
  side that `integrate.solve_ivp` and the other integrators take. The terms are derivatives by finite differences of order 2 to 8 on equal or unequal
  spacing, derivatives from one side and fluxes by `upwind`, `upwind3`, `weno5` or `central`; the ends are periodic, Dirichlet, Neumann, Robin or open,
  with values that may move with the time. Solutions carry gradients in the start and in `args`. **`pde.method_of_lines_sparsity`** answers the
  places its Jacobian fills, for `solve_ivp`'s `jac_sparsity`.
- **Saved programs may slice, join and pad** (`slice`, `cat`, `pad` of a Session) in every solver that evaluates them, with gradients.
- `integrate.forward_sensitivity` and `integrate.multiple_shooting` integrate up to 16384 values, states and derivatives together (1024 before).

### Coupled problems

- **`coupling.solve_coupled`** advances two saved programs, each with a state and a step of its own, that exchange what they write: explicit and
  implicit schemes, serial and parallel, with relaxation, Aitken's factor or the interface quasi-Newton method, substeps, and Lie's and Strang's
  splittings of one equation. Batches of starts and of `args` are solved at once. Answers carry gradients in the start, `args`, the first reads and
  the transfers, through an implicit window by implicit differentiation; **`coupling.solve_coupled_vjp`** answers them without a Session.
  A stiff or large participant gives its matrices, `M u' = L u + f`, sparse as `fem.assemble_matrix` answers them (`first_kind="linearly-implicit"`,
  `first_linear`, `first_mass`): its steps are linearly implicit Euler steps over a sparse factorization, with gradients in the matrices' numbers.
- **`coupling.coupled_program`** joins two rates and their exchange in one program for `integrate.solve_ivp`, `optimize.root` and the other solvers;
  with `kind="form"` two finite element forms in one block system for `fem.solve`.
- **`coupling.transfer_matrix`** carries a field between meshes of intervals, triangles or tetrahedra as a sparse matrix: by its values, or by a
  projection that keeps its integral.

### Hybrid dynamical systems

- **`integrate.solve_ivp(reset=, event_times=)`**: an event, or a given time, changes the state, and the integration goes on from
  there: bounces, switches and modes, doses. `y_resets` holds the states after the events. Every method takes them, in float32 and in float64, and
  each state of a batch has its own events. In a recording Session the gradients go across each event, its own time's motion counted (the
  saltation matrix), to `y0` (one state or a batch), `args`, `t_span`, `t_eval` and `event_times`; a banded Jacobian, `min_step` and a tolerance for each
  component are taken with them.
- **`reset_steps=True`** of `integrate.solve_ivp`, `integrate.forward_sensitivity` and `dae.solve_dae` applies the last row of `reset` at the end of
  every accepted step: a projection onto a constraint or an energy, by every method, at its own step and order, with gradients. The program
  `to_program("projection")` of a compiled equation system is such a row.
- **`integrate.forward_sensitivity`** takes both too, answers `y_resets` and `dy_resets`, and carries gradients across the events.
- **`dae.solve_dae`** takes both: the state a reset answers is made consistent with the algebraic equations.
- **`dde.solve_dde`** takes both: the equation reads the jump again a delay later.

### Differential equations in float64

- **`integrate.solve_ivp(dtype='float64')`** integrates by every method, LSODA too, in float64: `y0`, `args`, the numbers of `fun`'s and `jac`'s
  program as they were written, the steps, the events and the answers `y` and `y_events`, with `rtol` down to SciPy's 2.2e-14. The same
  bits on every device, an Apple GPU included, where float64 is computed with integers and is much slower. The default stays 'float32'.
- **`dtype='float64'`** is taken by the continuous solution too (`dense_output`, `OdeSolution`), by the solver classes `RK45`, `RK23`,
  `DOP853`, `Radau`, `BDF` and `LSODA`, by `odeint`, by every integrator of `integrate.ode` (`set_integrator(dtype='float64')`), by `cde.cdeint`, the interpolations that make its paths, `CubicSpline`, `LinearInterpolation` and `path_evaluate`, and by
  `sde.sdeint` and `sde.brownian_interval`, which draw float64 normals then, and by the finite elements of `fem`: the mesh makers, `refine`,
  `function_space`, `tabulate`, `assemble_matrix`, `assemble_vector`, `assemble_vjp` and `dirichlet_bc`, the forms given as programs and their gradients
  `residual_vjp`, `solve_vjp` and `evaluate_vjp`, by every solver of `pde`, the spectral ones
  with their Fourier transforms in float64, and by `dde.solve_dde`, `mechanics.solve_hamiltonian`, `dae.solve_dae` and `dae.consistent_initial_conditions`, the last ones with `reset` and `event_times` too. A float64 call has no gradient in a recording `Session`: `backward` says so.
- **Large stiff systems in float64**: `integrate.solve_ivp(dtype='float64')` takes `linear`, `mass`, `fun_implicit`, `linear_solver`,
  `preconditioner`, `M` and a sparse `jac_sparsity`, by every method of the large-state form. `linear` and `mass` are then matrices, sparse or dense.
- **`integrate.forward_sensitivity(dtype='float64')`** integrates a solution and its derivatives in `y0`, `args` or `t0` in float64, by every method, of
  one state or a batch, with events and resets, and in the form for large states.
- **`dae.solve_dae_vjp`** and **`dae.consistent_initial_conditions_vjp`** take `dtype='float64'`: the steps of a float64 solve taken backward in float64.
- **The transforms of `fft` and the flows of `pde` take `dtype='float64'`**: `fft.fft`, `rfft`, `fftn` and the others; `navier_stokes_2d`, `navier_stokes_3d`,
  `reaction_diffusion`, `darcy`, `finite_volume`, `navier_stokes_walls` and `lattice_boltzmann` with their `_vjp`. In a recording `Session` such a
  call has float64 gradients where an array it is given is a float64 tensor. The default stays 'float32'.
- **`pde.method_of_lines(dtype='float64')`** writes the numbers of the grid into its program in float64, for a `solve_ivp` with `dtype='float64'`.
- **Fits, eigenvalues and reduced models in float64**: `optimize.least_squares`, `integrate.multiple_shooting`, `linalg.eig` and `linalg.eigvals` (of one matrix), and
  every function and class of `mojolearn.dmd` (`DMD`, `pod`, `operator_inference`, `deim` and the others, of real snapshots) take `dtype='float64'`: the arrays and the
  program's numbers as they were given, and float64 or complex128 answers with the same bits on every device. The default stays 'float32', and a recording `Session`
  says that such a call has no gradient. `integrate.continuation` decides the stability of a point by float64 eigenvalues.
- **`cde.cdeint`** warns, as `solve_ivp` does, where `rtol` is under the precision's own and is raised to it.

### Large stiff systems without a dense matrix

- **`integrate.solve_ivp` integrates one large state by sparse or matrix-free linear algebra**: `M y' = L y + f(t, y)` with `linear=` L and
  `mass=` M as sparse matrices or linear operators, `f` a program. `linear_solver='sparse'` orders the matrix once and factors its numbers
  again when they change; `'gmres'`, `'bicgstab'` and `'cg'` need only products, with `preconditioner='jacobi'` or `'ilu'` or your own `M=`.
  A sparse `jac_sparsity` takes this path too. Empty rows in `mass` are algebraic equations, and the start is made consistent with them.
- **Three methods that treat the parts of an equation apart**: `method='ARK324L2SA'` (an additive Runge-Kutta pair: `linear` or
  `fun_implicit` implicit, `fun` explicit), `'ExponentialEuler'` and `'ETDRK4'` (`linear` solved exactly; `contour_points=` sets their accuracy
  and how far eigenvalues with imaginary parts may turn in a step).
- **`integrate.solve_ivp_vjp`**, the gradient of such a solve in `y0` and `args`, and with `matrix_gradients=True` in the numbers that `linear` and
  `mass` store, by the continuous adjoint on the transposed sparse systems; in a recording `mojolearn.ops` Session it is the gradient of
  `solve_ivp`. `integrate.forward_sensitivity` takes `linear`, `jac_sparsity`, `linear_solver` and `preconditioner`, for one state or a batch,
  and its derivatives carry gradients (`grad_dy`).

### Fluid dynamics and reacting fields that can be differentiated

- **`pde.navier_stokes_2d`** and **`pde.navier_stokes_3d`**: the incompressible Navier-Stokes equations on a periodic box, pseudospectral and
  dealiased, a batch of flows in one call, each with its own viscosity, with a forcing as an array or as a saved program of the time and the place.
  They answer the fields, the energy and the enstrophy. A `closure`, a formula or a neural network of the velocity's gradient, adds the stress of the
  scales that the grid leaves out, and is learned through the solver.
- **`pde.reaction_diffusion`**: several species that react by a saved program, diffuse at their own rates and are carried by a velocity; without a
  reaction, the advection-diffusion equation.
- **`pde.navier_stokes_walls`**: the same equations in a box with (moving) walls or in a channel, by Chorin's projection method on a staggered grid, with the
  pressure solved outright; differentiable in the start, the viscosity, the forcing and the walls' velocities.
- **`pde.finite_volume`**: the compressible Euler equations in one, two or three dimensions and the shallow-water equations over a bed and on a turning earth,
  with Rusanov, HLL and HLLC fluxes, minmod, van Leer, superbee and WENO reconstructions and strong stability preserving steps; differentiable in the
  state at the start, the bed, a forcing, `gamma`, `gravity` and `coriolis`.
- **`pde.lattice_boltzmann`**: the lattice Boltzmann method on nine velocities with walls and a force, differentiable in the start, the viscosity, the
  force and the density.
- **`pde.darcy`**: the pressure of a flow through a medium whose permeability varies, in one, two or three dimensions, a batch of media in one call; its
  iterations depend on the contrast of the permeability and not on the grid, and a warning says where they ended above `tol`. Differentiable in the permeability and
  the source.
- The time-stepped ones take their diffusion exactly (`method='ETDRK4'`) or implicitly (`'ARK324L2SA'`), and carry the exact gradients of their steps in the fields at
  the start, the viscosity or the diffusivities, the forcing, `args` and the velocity, in a recording Session or by their `_vjp` functions.

### State estimation with ensembles and with your own models

- **`statespace.ensemble_kalman_filter`** and **`ensemble_kalman_smoother`**, with perturbed observations (`method='enkf'`) or the symmetric
  transform (`'etkf'`), multiplicative inflation and a localization by `gaspari_cohn`; **`ensemble_kalman_inversion`**, which finds a model's
  parameters without its derivative; and `EnsembleKalmanFilter`, which holds a model for both. The models are saved programs, evaluated at every
  member in one launch. All carry gradients in a recording Session.
- **`statespace.three_d_var` and `statespace.four_d_var`**, variational data assimilation: the state, or the first state of a model's trajectory,
  that a background and the observations agree on, by the incremental method or Newton's, with the adjoint of your own saved program. Strong and
  weak constraint (`transition_covariance`, `n_segments`), windows that cycle (`window`), many windows at once, backgrounds by a matrix, an
  operator, a localized ensemble or a mixture, and products with the analysis' covariance. A weak constraint of many segments and a small state is
  solved without iterations with `control_variable_transform=False`. The analyses carry gradients in a recording Session;
  **`four_d_var_cost`** is the full cost for an optimizer of your choice.
- **`ExtendedKalmanFilter` and `UnscentedKalmanFilter` take your own model**: `transition_functions` and `observation_functions`, the paths of two
  saved programs, whose answers carry gradients in the observations too.

### Differential equations with a learned term

- **`integrate.UniversalDE`** is an equation whose right side is a stated physical term and a neural network, `dy/dt = physics(t, y, p) + network(y, w)`.
  `fit` learns the weights and the physical numbers from observations at any times, with missing values, errors, bounds, numbers held, and an
  observation program, from one trajectory or several; by an optimizer on the solver's adjoint or by multiple shooting (`training`), with an
  optional stopping test (`tol`). `diffusion` makes it a stochastic equation, `delays` and `history` a delay equation. In a recording Session a
  fit of an ordinary equation that ended at a solution carries gradients in the observations. `to_program` answers the equation or one of its terms as a program. The functions are
  `integrate.universal_equation`, `universal_fit`, `universal_predict` and `universal_program`.
- **`SINDy.refine`** fits the coefficients an identification kept to the measured trajectory itself, through the solver.

### Mechanics: symplectic integration, Hamiltonian and Lagrangian networks

- **`mechanics.solve_hamiltonian`** follows a Hamiltonian system from its energy, a saved program: `leapfrog`, `symplectic_euler` and `ruth3` for an energy
  T(p) + V(q), `implicit_midpoint` for any, to the tolerance `tol`, and `order` 4, 6 or 8 by composition. In a recording Session its answer carries gradients in `y0` and `args`,
  from kept states (`adjoint='discrete'`) or by undoing the steps (`adjoint='reversible'`), whose memory does not grow with them.
- **`mechanics.HamiltonianNN`** learns an energy from states and their derivatives, and `solve` follows the learned motion;
  **`mechanics.LagrangianNN`** learns from coordinates, velocities and accelerations. Their answers carry gradients in the weights and the states,
  and a fit's last weights in its first ones and in the data.

### Fitting differential equations by multiple shooting

- **`integrate.multiple_shooting`** fits the numbers of a differential equation, a network's weights among them, and the states its
  segments start from, to observations of its solution: the time is cut into segments (`n_segments` or `segment_times`) that are integrated
  at once and made to join by a penalty (`continuity_weight`) or exactly (`continuity='constraint'`). Several trajectories are fitted together,
  and `observe` is a program of what was measured where that is not the state itself. In a recording Session its `args` and
  `states` carry gradients in the observations and their errors, in a given `y0` and in the bounds. One segment is single shooting, to the bit.
  The memory and the work of a fit and of its gradients grow as the number of segments: a step eliminates them by pairs with orthogonal
  reflections (`tr_solver='exact'` and `solver='lm'`), or asks for products alone (`'lsmr'`). `return_grad` answers the cost's gradient, and
  `hess_rhs` the solution of a system with its second derivative, which is not made, under gaps that stay closed with `'constraint'`.
- **`control.ilqr`, `mpc_step` and `mpc_simulate`** take `method='multiple_shooting'`, which starts from states that need not join
  (`x_init` of `ilqr` and `mpc_step`), and so plans for a plant that runs away under the controls it starts from.

### Reaction networks and jumps

- **`mojolearn.kinetics`**: `ReactionNetwork` holds a network by the two whole-number matrices of its reactions. `network_structure` answers its
  stoichiometry, conservation laws, deficiency, reversible pairs and the pattern of its Jacobian, in whole numbers; `network_program`
  writes its rate equations for `integrate.solve_ivp`, its propensities, or the noise of its chemical Langevin equation for `sde.sdeint`, with
  mass action, Michaelis-Menten or Hill rates.
- **`kinetics.simulate_network`** simulates it as a jump process, many paths at once, by Gillespie's direct method, by the next-reaction method or by
  tau-leaping, with rates by law or by a program of your own. With `return_score=True` the gradient of an expectation in the rates is estimated
  by the score function in a recording Session.
- **`sde.sdeint` takes `jump_rate` and `jump_effect`**, which add jumps to a stochastic differential equation at rates that may depend on its state.

### Physics-informed networks and neural operators

- **`neuralops.PINN`** fits a network to a differential equation, given as a saved program of the points, the values and the derivatives it
  names, and to values or derivatives at points, each with its weight. Collocation points come from a uniform, Latin hypercube or Sobol
  sampler, `refine_every` adds points where the equation holds worst, and unknown numbers of the equation are fitted from
  `coefficients` into `coefficients_`.
- **`neuralops.PINO`** fits a Fourier neural operator, the model of `nn.FNO`, to an equation on its grid, with solutions or without them
  (`neuralops.pino_init`, `pino_fit` and `pino_evaluate`, the last with gradients in the weights and the functions).
- **`neuralops.DeepONet`** learns an operator from functions at sensors, from its values, from an equation, or from both. The functions
  behind it and `PINN` are `neuralops.network_init`, `network_fit` and `network_evaluate`, the last with gradients in the weights, the
  points and the functions.
- **The weights a fit answers carry gradients in what it was fitted from.** In a recording Session `neuralops.network_fit` and
  `pino_fit` are differentiated through every step of Adam: in the first weights, in `x`, `y`, `sample_weight` and an operator's
  functions. `network_fit_backward` and `pino_fit_backward` answer the same gradients, and the learning rate's, outside a Session.
- **`nn.FNO`** builds a Fourier neural operator in one, two or three dimensions as a `Sequential`, with neuraloperator's `n_modes`,
  channel MLP and skips. New with it:
  `Sequential.spectral_conv2d` and `spectral_conv3d`, and `neuralops.spectral_conv3d` with its backward.

### Options of the new modules

- **`rl`**: `DQN(n_steps=)`, `PPO(clip_range_vf=, target_kl=)`, `SAC(action_noise=)`, and the gradient of `observe` through A2C's and PPO's updates.
- **`streaming`**: `macro_clusters` answers the clusters of a `CluStream` (`n_macro_clusters`, `time_gap`, `seed`) or a `DenStream`
  (`n_samples_init`) itself, and the cluster of new rows.
- **`conformal.SplitConformalRegressor`** scales its intervals row by row (`conformity_score='residual_normalized'`).
- **`Sequential`**: a model with an input of several axes takes the options of its recurrent, normalization, padding, attention and loss layers.
- **`causal`**: `const_marginal_effect` follows the shape of `T`, and `CausalForestDML.fit` takes the arguments of econml's. **`tsml`**'s scalings take `per_timeseries=False`.
- **`moo`**: R-NSGA-II takes `weights`, `normalization` and `extreme_points_as_reference_points`; SPEA2 scales its distances with `normalization`.
  R-NSGA-II's default scale is now the first front's range.
- **`AlternatingLeastSquares`** fits a sparse `user_items` and `feedback='explicit'`, and answers `similar_users`, `recalculate_user`, `recalculate_item` and `explain`. Its `training_loss_` of a matrix with numbers below 0 weighs them by their size, as the fit does. **`geostat.vario_estimate`** takes `bin_no` and `max_dist`.
- **`bandits.arm_probabilities`** answers for the Thompson samplers, by quadrature, for at most 256 arms (a `LinTS` with `n_arm_features` as the mean over
  held draws of what its arms share), and `arm_probabilities_vjp` their gradients in the record and (`wrt='contexts'`) in the contexts of `LinTS` and `LogisticTS`,
  and (`wrt='arm_features'`) in the features of a `LinTS`' arms.
- **`bandits`**: `suggest`, `observe`, `arm_scores`, `arm_probabilities` and their `_vjp` take `along`, a direction in the argument that
  `along_of` names, and then answer their derivative in that direction. In a recording Session the gradients of a bandit's record carry gradients themselves.
- **`streaming.micro_clusters_vjp`** pulls gradients in the centers, weights and radii of micro-clusters back into the model they are read from, a model with `time_gap` or `n_samples_init` too.
- **`tensor`**: every decomposition that takes `svd` takes `'symeig_svd'` and `'randomized_svd'` too. `non_negative_parafac_hals` takes
  `sparsity_coefficients`, `exact` and a list of modes in `nn_modes`, `parafac2` takes `nn_modes` for its first and third factor, and `parafac`
  takes `sparsity` and answers the sparse tensor beside the components as `sparse_component`.

### Gradients through more fits

- **`streaming.test_then_learn_values` carries gradients for every regressor**: the adaptive tree and the adaptive forest too, through
  each tree's drawn rows, the trees that took another's place and the errors a forest weighs its trees by.
- **`tensor.parafac2` carries gradients.** In a recording `mojolearn.ops` Session its weights, factors and projections have gradients
  in the slices, by the implicit function theorem at the fit: where the sweeps have come to rest at factors that the slices determine,
  for at most 64 numbers in the three factors together, with `nn_modes` too. A fit the slices do not determine is refused in words.
- **The gradients of `parafac`, `non_negative_parafac` and `non_negative_parafac_hals`** go through a fit with `mask`, `sparsity` (its
  `sparse_component` too), `sparsity_coefficients` or a list in `nn_modes`.
- **The micro-clusters of a stream carry gradients.** In a recording Session what `streaming.micro_clusters` answers of a `CluStream` or a
  `DenStream` (centers, weights, radii) has gradients in the model, and `streaming.cluster_many` carries them on to the rows it was given
  and to the model before them, with the micro-cluster each row goes to held. The new `streaming.cluster_many_vjp` is that backward step
  by itself. The radius 0 of rows at one point has no slope and is refused in words.
- **`BernoulliTS`' scores carry gradients to its record.** `bandits.arm_scores_vjp(wrt='state')`, and so `arm_scores` in a recording
  Session, answers the gradient of the Beta draws in the sums of the rewards: that of the quantile at each draw's level (the implicit
  reparameterization gradient), whose mean is the gradient of a mean. (It was refused.)
- **The probabilities of a Thompson sampler carry gradients in a recording Session,** to its record and, of `LinTS` and `LogisticTS`, to
  the contexts.
- **`integrate.forward_sensitivity(wrt='t0')`** answers the derivative of the solution in the time it starts at, integrated beside the
  solution like the derivatives in `y0` and `args`: `dy` is `(n, 1, m)`. The times and states of events have it too, and it carries
  gradients in `y0` and `args`.
- **`integrate.forward_sensitivity` takes a batch of initial states**, `y0` of shape `(B, n)` with `t_eval`, as `solve_ivp` does: `y` is
  `(B, n, m)` and `dy` `(B, n, K, m)`, each state integrated in steps of its own, with gradients in `y0` and `args`.
- **Gradients in what a causal estimate is adjusted by.** `causal.linear_dml_residuals`, `linear_dml_fit` and `causal_forest_fit` carry
  gradients to `X`, `W` and `sample_weight`, the folds' models moving with them, and `causal.att_gt` to `covariates`, by each of
  `est_method`'s three ways. The backward steps are functions by themselves: `causal.linear_dml_residuals_vjp` and `causal.att_gt_vjp`.
- **Fitted attributes carry gradients through the fit**, and second derivatives of a prediction go through them: `KernelRidge.dual_coef_`,
  `StandardScaler`'s `mean_`, `var_` and `scale_`, `PCA.components_`, `coef_` and `intercept_` of `Ridge` and `LinearRegression` with
  several targets, and `dual_coef_`, `intercept_` and `support_vectors_` of `SVR` and a two-class `SVC`.
- **`optimize.minimize`'s `hess` and `fmin_ncg`'s `fhess` take a program**, a `UserObjective` that answers the n x n values of the
  Hessian, for every method that reads one, `dogleg` and `trust-exact` too.
- **`differentiate.group_columns` in few passes on a device**: a band's groups are written at once, and another pattern is coloured in a
  fixed mixed order of its columns, whose waiting chains are short. Its groups differ from the earlier ones for a pattern that is no band.
- **`optimize.minimize_robust` takes more than 256 scenarios**: it solves for the ones that matter and adds those its solution breaks until
  there are none. A mean, and a tail of more than 255 scenarios, are summed over all of them side by side at each point. The gradients of
  `x` and `fun` follow, and that of `x` is no longer limited to 128 variables.
- **`tensor.randomised_parafac` and `tensor.robust_pca` carry gradients**, those of the steps that were made, with the drawn rows and the number
  of steps held: `tensor.randomised_parafac_vjp` and `tensor.robust_pca_vjp`. A start by the tensor's singular vectors
  (`init='svd'`, by any of the three words of `svd`) is differentiated with the sweeps.
- **Second derivatives of `bandits.estimate_policy_value`, `cumulative_regret` and `choose_arms`.**
- **`streaming.micro_clusters`' weights and radii carry gradients** in a model made with `time_gap` or `n_samples_init` too.

### Uncertainty in many inputs

- **`differentiate.propagate(method='pce', grid='smolyak')`** evaluates the program on Smolyak's sparse grid in the place of all
  `(order + 1)^n` points of the tensor grid: exact for the same polynomials, 221 points for 59049 at ten inputs and order 2. The grid is the
  one `mojolearn.pce` joins for `generate_quadrature(sparse=True)`; gradients in a recording Session pass as on the tensor grid.

### Second derivatives through the library's functions

- **`Session.hvp` passes through a function of the library.** The Hessian's product of a loss whose graph calls, for example,
  `special.erf` or `linalg.solve` is exact: the function's derivative rule is itself differentiated in the function's inputs. A function
  whose rule does not define a second derivative is refused by name.
- **`optimize.minimize` takes the exact Hessian of an objective that calls the library.** `dogleg`, `trust-exact`, `trust-ncg`,
  `trust-krylov` and `trust-constr` with an exact `hess` ask each product of the Hessian once, where they took a difference of two
  gradients; where a function of the objective has no second derivative the difference is taken, as before, and any other error is raised.
  `hessp` is read beside such an objective too.
- **`Program.grad`, `vjp`, `jvp`, `jacrev`, `jacfwd` and `hessian` serve a program that calls the library.** The derived program takes
  each function's derivative by the function's own rule when it runs, and is differentiated again like any program: `grad` of `grad`,
  `jacfwd` of `grad`, a mixed partial (`jacrev` in one input of the gradient in another) and `hessian` pass through
  `Session.function` calls, with tensors of any number of dimensions.
- **`Session.backward(create_graph=True)` and `vjp(create_graph=True)` pass through a function of the library** and through a custom
  operation: the recorded gradient is a tensor that moves with the inputs, and a second backward runs.
- **A second derivative passes through a rule that reads another output of its call** (the eigenvalues of `linalg.eigh`, whose rule
  reads the eigenvectors): that output is differentiated by its own rule. A rule that reads a fitted attribute is refused by the
  attribute's name where the attribute has no rule of its own.
- **`differentiate.check_gradient(mode='forward')`** forms the program's Jacobian by columns, one forward sweep a variable. For a
  program that calls the library the forward sweep differentiates each function's derivative rule a second time, so it checks that a
  rule can be differentiated again.
- **A device optimizer steps tensors that lie one behind another in one launch** on NVIDIA and AMD GPUs (the sequence optimizers' step
  on device tensors: SGD, Adam, AdamW, RMSprop, Adagrad, Lion, Adamax, NAdam). The updated words are the same.

### A program's memory is planned with its values' sizes

- **A program larger than the GPU is refused before it starts**, in words that give the bytes it holds at one time, the device's memory
  and its largest value: `Program.run` and `Program.profile` at the captured shapes, and `Program.fit` whose batch has the captured shape
  (by the least one training step holds). On an Apple GPU, whose memory is the machine's, `Program.validate` states the figures and
  nothing is refused by them.
- **A run reserves less storage.** Storage that a value no longer needs is taken by the next value it fits, and an elementwise operation
  (`relu`, `gelu`, `scale`, ...) that alone reads its operand writes its result where the operand was. The answers are the same bits;
  nothing is added to a run.

### The new modules follow their references' documentation

- **Names, orders and defaults** of the modules new in this release are those POT, qpth, NumPyro, PyDMD, SALib, PySINDy, Pymanopt, Chaospy,
  torchcde, MNE, scikit-survival, BoTorch, TensorLy, BlackJAX and GSTools document: `ot.da`'s `fit(Xs, ys, Xt, yt)` and `fit_transform`, `cvxlayers`' `(Q, p, G, h, A, b)`,
  `SVI.run(rng_key, num_steps, *args)`, `SINDy.fit(feature_names=)`, polynomials called with one array a variable, `CSP(restr_type=None)`,
  and `bayesopt`'s squared exponential kernel by default, `optimize_acqf(options=)` and `prune_baseline`. A default that would let the clock
  or the machine decide an answer is not followed, and the parameter's documentation says so.
- **`causal`**'s `IV2SLS`, `IVLIML`, `IVGMM` and `PanelOLS` take linearmodels' arguments and `LinearDML`, `SparseLinearDML` and `CausalForestDML` econml's:
  `max_features` by its words, a count or a share, `alpha='auto'` with `n_alphas`, `n_alphas_cov` (10), `max_iter` and `tol`; what a fit does
  not serve is refused by name. `att_gt` reads covariates at the earlier of a cell's two times, as `did` does.
- **`tsml`**: the soft-DTW functions, `softdtw_barycenter` and the estimators with `metric='softdtw'` take the Sakoe-Chiba and Itakura bands, with
  gradients; the scalings take `per_feature`, `time_series_resampler` the longest series' length by default, and `motifs` `atol`.
- **`standard_bins`** takes `(pos, dim, latlon, mesh_type, bin_no, max_dist, geo_scale)` in GSTools' order, and **`geo_scale`** there and in
  `vario_estimate` gives a `latlon` variogram's bins in kilometres or degrees.

### Uncertain inputs, sparse Jacobians and learned programs

- **`differentiate.propagate(f, mean, cov, method=)`**: the mean and the covariance of a program's answer at uncertain inputs, to first order
  ('linear'), by the unscented points ('unscented'), by draws ('monte_carlo') or by a polynomial chaos expansion ('pce'), with gradients in the mean,
  the covariance and the program's numbers.
- **`differentiate.group_columns(A)` and `sparse_jacobian(f, x, sparsity)`**: the exact Jacobian of a program whose nonzeros are known, by one
  forward sweep a group of columns that share no row: three sweeps for a tridiagonal one of any size.
- **`LinearOperator.jacobian(f, x)`** (`sparse.linalg.operator_jacobian`): the Jacobian of a program at a point as a linear operator, with both of its
  products and no matrix formed, for every solver of `sparse.linalg`: a Newton step is `gmres(J, -f)`.
- **`jac_sparsity`** of `optimize.least_squares`, of `integrate.solve_ivp`'s 'Radau' and 'BDF' and of the solver classes `integrate.Radau` and `BDF`: the
  exact Jacobian in one sweep a group of columns that share no row of the structure, with the numbers of the dense one.
- **`optimize.minimize(hessp=)`** takes a program of the Hessian's product with a vector for 'Newton-CG', 'trust-ncg', 'trust-krylov' and 'trust-constr';
  without one they use the exact product of the objective's own program, as before. `optimize.fmin_ncg(fhess_p=)` is the same under SciPy's older name.
- **`differentiate.precision_plan(values, budget, slopes, shapes, f=)` and `hold_formats`**: which number format, from FP32 to INT4, can hold each tensor of
  a program so that its answer moves by at most `budget`, as data, with the error and the bytes of every choice; and the tensors held so. With `f` a saved
  program they plan its own inputs, parameters and operations, and run it with each held in its format.
- **`optimize.minimize_robust(fun, x0, scenarios, measure=)`**: the worst case, the mean or the mean of the worst part of a program over scenarios of
  its uncertain numbers, minimized, with a constraint that holds in every scenario or in all but a given share of them. Its value and its
  solution have gradients in the scenarios, in `args` and in the bounds in a recording Session.
- **`integrate.forward_sensitivity(fun, t_span, y0, args)`**: the solution of an initial value problem and its derivatives in `y0` and `args` at every
  answered time, integrated together by any of `solve_ivp`'s methods, with gradients of both; with `events`, the derivatives of each event's time and of
  the state there (`dt_events`, `dy_events`), which have gradients too.
- **`Sequential.quadratic_program(n_ineq, n_eq=0)` and `nn.QuadraticProgram`**: a layer that answers the solution of a quadratic program whose cost
  and rows are learned (OptNet), by `cvxlayers`' own solve and gradient.
- **`Sequential.equilibrium(max_iter=50, tol=1e-8)` and `nn.Equilibrium`**: a layer that answers the root z = tanh(W z + x + b) of a learned system (a
  deep equilibrium model), differentiated at the root and refused where the solve did not settle.

### Several objectives at once

- **`mojolearn.moo`**: `minimize` searches for the trade-offs of several objectives and constraints, a saved program, by NSGA-II, NSGA-III,
  SPEA2, R-NSGA-II or MOEA/D, new members evaluated together and the population kept on the device; `get_reference_directions`; `non_dominated_sort`,
  `crowding_distance`, `is_non_dominated`, `nondominated_partitioning`; the exact `hypervolume`, whose cost in many objectives is bounded in words, `gd`, `gd_plus`,
  `igd`, `igd_plus` and `spread`; `scalarize`, which makes one objective of several for `optimize.minimize`. The hypervolume, the indicators,
  the scalarizations and the crowding distance carry gradients. The names are pymoo's and BoTorch's.
- **`bayesopt`** has `ExpectedHypervolumeImprovement`, `qExpectedHypervolumeImprovement`, `qNoisyExpectedHypervolumeImprovement` and
  `qNParEGO`, which `optimize_acqf` and `optimize_acqf_discrete` take as the others. The array that stands for an acquisition function is
  laid out anew: make one again that an earlier build made.

### Instruments, panels, synthetic controls and causal forests

- **`causal`** has the estimates of linearmodels, did, synthdid and econml that were missing: `IV2SLS`, `IVLIML` and `IVGMM`
  (first-stage and weak-instrument statistics, Sargan's and Hansen's tests, robust and clustered covariances), `did_2x2`, `PanelOLS`
  (effects of entities and times, two-way clusters), `demean`, `event_study` with its test of the times before the treatment, `att_gt`
  (Callaway and Sant'Anna's group-time effects and their averages, with covariates by `est_method` `'dr'`, `'ipw'` or `'reg'`),
  `synthetic_control` (simplex weights, placebos among the donors and, with `placebo_time`, in time, `lambda_` for a ridge) and
  `synthetic_did`, `LinearDML`, `SparseLinearDML` and `CausalForestDML` (one treatment or several) with `effect`, `effect_interval`,
  `ate` and `const_marginal_effect`. The models inside the last three are any estimators of the library.
- In a recorded `Session` the coefficients, the residuals, `att_gt`'s effects, the synthetic controls' weights, the effects with their
  intervals, and with their default models the double machine learning fits and the causal forest's leaves carry gradients.
- In `synthetic_control` the importance `V` of the predictors is `'equal'`, `'inverse_variance'`, numbers, or `'search'`: the one whose
  weights follow the treated unit's outcomes before the treatment best, found from a fixed start.
### Learning from a stream

- **`streaming`** learns from rows that come one after another, with River's names. `HoeffdingTreeClassifier`, `HoeffdingTreeRegressor`,
  `HoeffdingAdaptiveTreeClassifier`, `HoeffdingAdaptiveTreeRegressor`, `ARFClassifier` and `ARFRegressor` (adaptive random forests),
  `OzaBaggingClassifier` and `OzaBoostingClassifier` see each row once: `learn_many(X, y)` takes a batch and leaves the same model, to the
  last bit, as its rows one by one, and `test_then_learn(X, y)` answers each row before it learns it. `ALMAClassifier`, a linear classifier of two classes with a large margin, learns the same way.
- **`streaming.ADWIN`, `DDM`, `EDDM`, `PageHinkley` and `KSWIN`** say where a stream changed, `update(x)` taking one value, a batch or many
  streams side by side; `streaming.Quantile` keeps a running quantile in five numbers.
- **`streaming.CluStream` and `DenStream`** keep a stream's micro-clusters, which `macro_clusters` groups at any time.
- In a recording `ops.Session` a running quantile carries a gradient in its values, and what a regressor answers in
  `test_then_learn_values` one in the rows, the targets and the weights it learned from.
- **`streaming.progressive_val_score`** scores any estimator with a `partial_fit` on each batch before it learns it.
- A model and a detector are one array each: they are saved, sent and gone on from like any other.

### Tensor decompositions

- **`tensor`** decomposes arrays of several axes, with TensorLy's names: `parafac` (CP, with missing values, a ridge and a line search),
  `parafac2` (slices of different heights),
  `non_negative_parafac`, `non_negative_parafac_hals`, `randomised_parafac`, `symmetric_parafac_power_iteration`, `hosvd`, `tucker`,
  `partial_tucker`, `non_negative_tucker`, `tensor_train`, `tensor_train_matrix` (a layer's weights as a tensor train), `tensor_ring` and
  `robust_pca`; puts them together again (`cp_to_tensor`, `tucker_to_tensor`, `tt_to_tensor`, `tr_to_tensor`, `tt_matrix_to_tensor`);
  and has the products they are made of (`unfold`, `fold`, `mode_dot`, `multi_mode_dot`, `kronecker`, `khatri_rao`, `inner`, `outer`,
  `unfolding_dot_khatri_rao`). The order of the components and the signs are fixed, so every device answers the same factors.
- In a recorded `Session` the products and the reconstructions carry gradients, and so do the factors of `parafac`, the nonnegative CP
  fits, `hosvd`, `tucker`, `partial_tucker`, `non_negative_tucker` (with `normalize_factors`), the tensor trains and the tensor ring, and
  the weights and the factor of `symmetric_parafac_power_iteration`, in the tensor.

### Recommendation

- **`recsys`** lists items for users from what they bought, watched or rated, with the names of implicit, Surprise and fastFM:
  `als_fit` (alternating least squares of implicit and explicit feedback, sparse or dense; it and the estimator `AlternatingLeastSquares` solve
  their rows by one body, with a stored number's weight 1 + alpha |r| here and alpha r there),
  `BayesianPersonalizedRanking`, `LogisticMatrixFactorization`, `SVD`, `SVDpp`, the
  factorization machines `FMRegression` and `FMClassification` (field-aware with `fields`), and the neighbors `ItemItemRecommender`,
  `CosineRecommender`, `TFIDFRecommender` and `BM25Recommender`, of items or of users. `recommend`, `similar_items` and `similar_users` serve
  many users in one call, and `als_explain` says which of a user's items a score comes from. `train_test_split` and `leave_k_out_split` deal the
  entries out; `precision_at_k`, `recall_at_k`, `mean_average_precision_at_k`, `ndcg_at_k`, `AUC_at_k` and `ranking_metrics_at_k` judge the lists.
- Fits by sampled steps give one answer on every device: no two steps write one number, and every draw is a function of the seed.
- On a GPU a sparse matrix is read where a `Session` has it, in any format, and a weighted matrix or a split stays there.
- In a recorded `Session`, `fm_predict`, `fm_predict_proba`, `svd_predict`, `bpr_loss`, `als_recalculate_user`, `als_recalculate_item` and
  `als_fit` with `use_cg=False` carry gradients; so do `svd_fit`, `svdpp_fit`, `fm_regression_fit` and `fm_classification_fit` through every
  step, and the scores, similarities and weights of `recommend`, `similar_items`, `similar_users`, `neighbor_recommend`, `item_item_fit`,
  `bm25_item_item_fit`, `als_explain`, `tfidf_weight` and `bm25_weight`, the items and neighbors chosen held.

### One program for many units, and programs of derivatives

- **`Program.vmap(in_axes=0, out_axes=0, axis_size=n)`** (automatic vectorization, as `jax.vmap`) answers the program that computes a
  captured program on `n` units at once. Elementwise operations, products of matrices, reductions and reshapes are batched in one launch,
  what does not depend on a mapped input runs once, and an operation without a batched form is written once a unit inside the one
  program; `Program.vmap_report` says which operation takes which route before anything runs. A program that calls
  `integrate.solve_ivp`, `optimize.minimize` or `optimize.root` for ONE problem and is mapped over its initial state or start holds one
  call, the solver's own launch across the problems; `linalg.qr`, `svd`, `svdvals`, `inv` and `det` likewise. A loss is reduced a unit in
  one launch, and a linear layer may have a mapped weight (an ensemble of models). `conv2d`, `conv1d`, `max_pool2d`, `avg_pool2d` and
  `cross_entropy` of class codes are batched in one launch as well. A gradient through a mapped `optimize.root` or `optimize.minimize`
  (`vjp_if` of the mapped program) is served, and through a mapped `integrate.solve_ivp` called with `adjoint='continuous'`.
- **`Program.grad`, `jacrev`, `jacfwd`, `hessian`, `jvp` and `vjp`** (as JAX's) answer the derivative of a captured program as another
  Program, which is run, saved, mapped (`program.grad().vmap(...)` for per-unit gradients) and differentiated again. They are served
  through softmax, linear layers, `where`, the common activations and the squared, absolute and logistic losses as well, so
  `loss.grad(argnums=w).vmap(in_axes=[0, 0, None], axis_size=n)` gives per-example gradients of a network with shared weights;
  `argnums` may be a list for the Jacobians and the Hessian.
- **Second derivatives reach further**: `backward(create_graph=True)`, `Session.hvp` and `Session.jvp` now pass through `abs`, `sin`,
  `cos`, `erf`, `softplus`, `reciprocal`, `pow` with a number, `floor`, `ceil`, `round`, `sign`, `where`, the comparisons, `gelu`, `silu`,
  `leaky_relu`, `elu`, the hard sigmoid and swish and `clamp`, and through every library function whose derivative rule is written with
  them. They also pass through tensors of any rank and the layers built on them: `permute`, sums and maxima over axes, the batched
  `matmul`, `cat`, slices, `take`, `index`, `embedding`, `conv2d`, `conv1d`, `max_pool2d`, `avg_pool2d`, the tanh form of `gelu`,
  `mish`, `prelu`, `pow` of two tensors, `minimum`, `maximum`, `expand`, `pad`, `cumsum`, `lgamma` and `digamma`.
- **Variational inference replays a model that is not elementwise once for all particles**: where the model's log density (or log
  prior) takes a particle's numbers as its first input, the program is mapped over the particles and the data is read once.
- **`optimize.linprog` carries gradients for a batch of programs and in its bounds**, in a recorded session: the solutions and the least values
  move with `c`, `A_ub`, `b_ub`, `A_eq`, `b_eq` and `bounds`, each problem by the constraints its own solution meets.
- **Draws stay on the device**: in a session on a GPU, `KernelDensity.sample`, `GaussianMixture.sample` and the copulas' `rvs` leave their
  points there for the next operation.
- **On the CPU library, `Session.function` knows what a function writes and takes**: a tensor marked as complex pairs is accepted where
  the function takes complex numbers, and an array a function writes in place is refused unless the call marks it, as on a GPU.
- **A sum or a mean with `dim=0` of a one-dimensional tensor in a saved program** is the sum of every element when a Session runs the
  program, as it was when a solver evaluated it (the two disagreed for programs recorded with the matrix form of the operation).
- **A derivative program answers what `backward` answers at a kink, and `Program.vmap_report` says a unit's bits**: `Program.grad`,
  `jacrev`, `jacfwd`, `hessian`, `jvp` and `vjp` give half to each operand of `minimum` and `maximum` at a tie and guard `pow` of two
  tensors at a base of 0 and at an exponent of 0, and a second derivative through `relu`, `abs`, `leaky_relu`, `elu`, `clamp` and the
  hard activations is that of the side the point is on, at the kink itself too (it was an infinity at exactly 0). `Session.hvp` through
  `pow` of two tensors answers 0, not NaN, where its guard holds at a base of 0. `vmap_report` gains `"same_bits"`: whether each unit of
  a mapped operation has the bits of the unmapped program on that unit, for this program's shapes and this count of units.
- **`Program.vmap` without `axis_size`** reads the count of units from the arrays of each run, as `jax.vmap` does; one Program runs on
  any count. Every method of `integrate.solve_ivp`, `optimize.minimize` (with shared `constraints` too) and `optimize.root` but `'lm'` is
  one call when mapped. A convolution with mapped kernels, the pools with options, the adaptive pools and the pools over one and three
  axes, `layer_norm` and `rms_norm` with mapped weights, and `cross_entropy` with `ignore_index` (its default) or class weights are
  batched in one launch. A call that is given a batch of problems already is written once a unit when its program is mapped.

### Optimal transport

- **`ot`** has the names of POT (Python Optimal Transport): `dist`; the exact plans and costs `emd`, `emd2`, `emd_1d`, `emd2_1d` and
  `wasserstein_1d`; the entropic ones `sinkhorn` and `sinkhorn2` (`'sinkhorn'`, `'sinkhorn_log'`, `'sinkhorn_stabilized'`,
  `'sinkhorn_epsilon_scaling'`, `'greenkhorn'`), several problems at once; `sinkhorn_unbalanced` and `sinkhorn_unbalanced2`; `barycenter`;
  `sliced_wasserstein_distance` and `max_sliced_wasserstein_distance`.
- **`ot.bregman`** goes from point clouds: `empirical_sinkhorn`, `empirical_sinkhorn2`, `empirical_sinkhorn_divergence`,
  `barycenter_sinkhorn`. **`ot.partial`**, **`ot.lp.free_support_barycenter`**, **`ot.gromov`** (`gromov_wasserstein`,
  `entropic_gromov_wasserstein` and their costs) and **`ot.da`** (`SinkhornTransport`, `EMDTransport`) serve partial transport, barycenters
  of clouds, spaces known by their own distances, and domain adaptation.
- In a recorded `Session` the costs and the plans carry gradients in the points, the cost matrix and the weights: a point cloud can be
  learned through its Sinkhorn divergence. **`ot.plan_vjp`** answers the gradient of a plan for a gradient of your own.

### Machine learning on time series

- **`tsml`** aligns series under tslearn's names: `dtw`, `dtw_path`, `soft_dtw`, `soft_dtw_alignment`, `gak` and the matrices `cdist_dtw`,
  `cdist_soft_dtw`, `cdist_soft_dtw_normalized` and `cdist_gak`, with Sakoe-Chiba and Itakura bands, several coordinates and series of
  unequal length; `lb_envelope` and `lb_keogh`; the barycenters `euclidean_barycenter`, `dtw_barycenter_averaging` and
  `softdtw_barycenter`; `TimeSeriesKMeans`, `KNeighborsTimeSeriesClassifier`, `LearningShapelets` and `shapelet_transform`; scalings and
  resampling of series.
- **`Rocket`**, **`MiniRocket`** and **`MultiRocket`** (sktime's names) turn series into features for a linear classifier; the drawn kernels
  are the same on every run and device.
- The six estimators read series, labels and fitted arrays where they lie on the device and leave their answers there. In a recording
  `Session` their methods carry gradients, in the series asked about and in the fitted ones.
- All six estimators are steps of a `Pipeline` and of a search, and are saved as every other.
- **`stump`**, `mass`, `motifs` (stumpy's names) and `discords` find the patterns a series repeats and the ones it does not, with windows
  scaled or, by `normalize=False` and `p`, as they are. **`allc`** and `atsc` follow a pattern that drifts; **`snippets`** finds the pieces
  that stand best for a series.
- In a recorded `Session` the distances, the barycenters, the settled fits of `time_series_kmeans_fit` and `learning_shapelets_fit`, the
  kernel transforms, `shapelet_transform`, the matrix profile and the scalings carry gradients in the series. `cdist_vjp`, `rocket_vjp`,
  `mini_rocket_fit_vjp`, `multi_rocket_vjp`, `shapelet_vjp`, `lb_keogh_vjp`, `dtw_barycenter_vjp` and `softdtw_barycenter_vjp` answer them
  for a gradient of your own.

### Equations of motion from data

- **`sindy`** finds sparse equations of motion in measured states, with PySINDy's names: `SINDy(optimizer, feature_library,
  differentiation_method).fit(x, t)`, `predict`, `score`, `simulate`, `equations` and `coefficients`; the libraries `PolynomialLibrary`,
  `FourierLibrary`, `IdentityLibrary`, `CustomLibrary`, `ConcatLibrary`, `TensoredLibrary`, `GeneralizedLibrary`, `PDELibrary` and `WeakPDELibrary` (integrals over drawn boxes of space and time); the derivatives
  `FiniteDifference`, `SmoothedFiniteDifference`, `SpectralDerivative` and `SINDyDerivative` (a spline's, or a trend filter's); the optimizers `STLSQ`, `SR3`, `ConstrainedSR3`, `SSR`, `FROLS`,
  `MIOSR` (the best subset of the features, proven by a branch and bound) and `EnsembleOptimizer`. Control inputs, several trajectories, given derivatives and discrete-time models are served.
- **`SINDy.to_program`** answers the identified model as a saved program: `integrate.solve_ivp` integrates it, `optimize` refines its
  coefficients, and a recorded session differentiates through either.
- In a recorded session the coefficients of a fit carry gradients in the data they were found in, by every optimizer, ensembles and equality
  constraints included; predictions, scores and simulations carry them in the states, the controls and the coefficients.

### scipy.fftpack, and more of scipy.io's files

- **`fftpack`** has the names of `scipy.fftpack` with its signatures and scales: `rfft`, `irfft` and `rfftfreq` in FFTPACK's order, the
  operators on periodic sequences `diff`, `tilbert`, `itilbert`, `hilbert`, `ihilbert`, `cs_diff`, `sc_diff`, `ss_diff`, `cc_diff` and
  `shift`, `convolve.convolve` and `convolve.convolve_z`, and the transforms it shares with `fft` (`idct` and `idst` without a norm are
  unscaled there). They run on the device and have gradients in `x`.
- **`io.readsav`** reads IDL's .sav files, **`io.FortranFile`** Fortran's unformatted sequential files, whose numbers `dtypes` names, and
  **`io.fortran_write`** writes them.
- **`io.matfile_version`** and **`io.varmats_from_mat`** are new; `io.loadmat` reads the objects of MATLAB's older classes;
  `io.netcdf_file` takes `maskandscale=True`.
- A file that cannot be read raises SciPy's own class, `MatReadError`, `MatWriteError`, `ParseArffError` or `FortranFormattingError`,
  each still a `ValueError`.
### Global sensitivity analysis

- **`mojolearn.sensitivity`** has SALib's interface: `ProblemSpec` (bounds, distributions and groups as a value), the samplers
  `sample.sobol`, `morris`, `fast_sampler`, `latin`, `finite_diff` and `ff`, and the analyses `analyze.sobol`, `morris`, `fast`,
  `rbd_fast`, `delta`, `dgsm`, `ff`, `pawn` and `hdmr` with bootstrap intervals whose draws are the same on every device.
- **`sensitivity.evaluate`** runs a saved `mojolearn.ops` program at every row of a sample in one launch, with its slopes, which
  `analyze.dgsm` takes in the place of finite differences. Samples carry gradients to the bounds, and the indices of `sobol`, `morris`,
  `fast`, `rbd_fast`, `dgsm`, `ff`, `delta` and `hdmr` to the model's values, those of `hdmr` to the points of the sample too.
- **`analyze.hdmr_emulate`** evaluates the expansion that `analyze.hdmr` fitted at new points, with its slopes: a model's cheap
  stand-in. `hdmr` answers it as `Em`. In a recorded session its values carry gradients to the points and to `Em`.
### Identifiability of a model's parameters

- **`sensitivity.identifiability`** says of each fitted parameter whether the observations determine it: identifiable, practically
  unidentifiable (too few or too noisy observations) or structurally suspect (only a combination with another parameter is seen), and why.
- **`sensitivity.profile_likelihood`** holds each parameter at the numbers of a grid and fits all the others again, every point of every
  profile side by side on the device, and reads likelihood-ratio confidence intervals from the profiles. A profile goes as far as the
  standard error and the confidence level say, or as far as `reach`.
- **`sensitivity.fisher_information`**, **`sensitivity_rank`** (the combinations of the parameters that are not seen),
  **`parameter_correlation`** and **`confidence_region`** take sensitivities from anywhere, `integrate.forward_sensitivity` included, or a
  saved program whose own derivatives are taken, in float64. They carry gradients, so an experiment can be designed by them.
- **`sensitivity.evaluate`** takes one sweep a variable where a program answers more values than it has variables.
### Design of experiments

- **`sensitivity.design.select`** chooses which k of N measurements tell most about a model's parameters (D-, A- or E-optimal): times of a
  differential equation, places of sensors, experiments. It picks the best one after another and then exchanges, every candidate scored side
  by side on the device; with the information there is already as `prior` it names the next measurement. `tol` says what an exchange must
  gain, and of equal candidates the first is taken. Its gradients reach `jac`, or the parameters `x` of a saved program, as those of
  `sensitivity.fisher_information` and `sensitivity.sensitivity_rank` do.
- **`sensitivity.design.optimality`** is the criterion itself, of one Fisher information matrix or a stack, with gradients, so weights, places
  and times can be optimized continuously.
- **`sensitivity.design.expected_information_gain`** is the Bayesian value of each of many designs by nested Monte Carlo, a `lower` and an `upper`
  bound, for a prior or for what is known after the measurements so far, with gradients to the model's predictions.
- **`integrate.forward_sensitivity`** carries gradients to the times of `t_eval` in a recorded session.
### Dynamic mode decomposition

- **`dmd`** finds the modes, frequencies and growth rates of a series of snapshots and forecasts it, with PyDMD's classes: `DMD` (exact and
  projected), `FbDMD`, `HankelDMD`, `HODMD`, `MrDMD`, `CDMD`, `RDMD`, `SpDMD`, `OptDMD`, `DMDc` (with control) and `BOPDMD` (exponents at
  uneven times by variable projection, without bagging). Every step is also a function of arrays (`dmd.dmd_fit`, `dmd.dmd_forecast`, ...).
- In a recorded `Session` the modes, eigenvalues and amplitudes of every fit carry gradients in the snapshots (and the inputs, or the times)
  where the eigenvalues are distinct, and forecasts in the modes, the eigenvalues, the amplitudes and the times.
- **Reduced models.** `dmd.pod` is the proper orthogonal decomposition of snapshots: centred or not, in an inner product of your own, by the
  singular value decomposition or the method of snapshots, its rank a number, a part of the energy or the optimal threshold.
  `dmd.pod_project` and `dmd.pod_reconstruct` take states to the basis and back. `dmd.galerkin_operators` projects a linear-quadratic model,
  its linear part a matrix or a `LinearOperator`, its quadratic part a list of entries, with its constant and the operator of its inputs, and
  `dmd.operator_inference` fits the reduced operators to data alone, with a penalty for each. `dmd.deim` chooses the rows at which a nonlinear term is sampled. All carry gradients.
- The functions and classes of `dmd` keep the weak directions of long states: a singular value counts as 0 below 8 sqrt(M) roundings of the
  largest and not M, 0.1 percent and not 12 for a million numbers a state. Up to 64 numbers nothing changes.
- **`dmd.reduced_program`** writes the reduced model, with a nonlinear term given as a program, as a program that `integrate.solve_ivp` and
  every other solver runs; with its operators as arguments a solution is differentiated in them.

### Polynomial chaos expansions

- **`mojolearn.pce`** has Chaospy's interface over the distributions of `mojolearn.stats`: `J` (independent variables, or dependent ones by
  a correlation matrix, with `inv`, `fwd` and `sample`), `generate_expansion` for any distribution with total-degree, hyperbolic or full
  tensor truncation, `generate_quadrature` with Gauss', Clenshaw and Curtis' and Leja's rules on full and Smolyak's sparse grids, both with one
  order or one a variable (where no rule is named, Clenshaw and Curtis' of a continuous variable with two finite ends, and Gauss' of a discrete one or one without such ends), `fit_quadrature`, and `fit_regression` by least squares or by a linear model of yours, `Lasso` for a sparse expansion.
- A fitted **`pce.Polynomial`** evaluates on the device and answers `E`, `Var`, `Std`, `Cov`, `Corr`, `Skew`, `Kurt` and the Sobol' indices
  `Sens_m`, `Sens_t` and `Sens_m2` from its coefficients, and `Perc` from draws. All of them have gradients in the coefficients, the
  values in the points too, and the fits in the model's evaluations; and nodes, weights, norms, the points of `J.inv` and `J.fwd`, the values, the fits, the
  statistics and the percentiles have gradients in the distributions' parameters.
### Variational inference

- **`mojolearn.infer`** fits a distribution to a Bayesian posterior, with NumPyro's names: `SVI` (`run`, `init`, `update`, `evaluate`,
  `get_params`), the guides `AutoNormal`, `AutoMultivariateNormal`, `AutoLowRankMultivariateNormal`, `AutoDelta` and
  `AutoLaplaceApproximation`, a `Guide` of your own, the losses `Trace_ELBO`, `TraceMeanField_ELBO`, `RenyiELBO` and `TraceGraph_ELBO`,
  minibatches (`data_size`, `subsample_size`) and `Predictive`. The model is a saved `mojolearn.ops` program of its log density, its
  sites on their own supports. Training runs on the device from the first step to the last, and one seed gives the same draws on every device.
- **`infer.elbo_loss`** carries gradients in the guide's parameters and in the data, so it can be the objective of any optimizer or a part of a
  larger recorded program; so do the draws, medians and quantiles of a guide, and predictions. A whole run (`svi_run`, `svi_update`) has
  gradients in the state it began from and in the data (`infer.svi_run_vjp`).

### More samplers

- **`MCMC` runs seven more samplers**, on the same models, chains and diagnostics as `HMC` and `NUTS`: `MALA`, `SliceSampler` (along random
  directions), `EllipticalSliceSampler`, `Gibbs` (each site by a draw from its normal full conditional, a slice update or a random walk),
  `SGLD` and `SGHMC` (minibatches of a regression's rows and a falling step size) and `ParallelTempering`.
- **`RandomWalkMetropolis`** tunes its scale during warmup with `adapt_scale=True`, toward `target_accept_prob`. `last_state` answers its scale
  as the step size.
- On a GPU the draws of an `MCMC` run stay there: a `Session` reads them without a copy to the host, and `summary` computes its diagnostics there.

### Optimization over manifolds

- **`manifoldopt`** minimizes a cost over the points of a manifold, with Pymanopt's names: `Euclidean`, `Positive`, `Sphere`, `Oblique`,
  `Stiefel`, `Grassmann`, `SpecialOrthogonalGroup`, `UnitaryGroup`, `SymmetricPositiveDefinite`, `PSDFixedRank`, `Elliptope`,
  `FixedRankEmbedded` and `Product`, each with its projection, retraction, transport, inner product, distance, exponential and logarithm where
  they have a closed form (`Stiefel`'s logarithm by geodesic shooting), and random points; `Problem`, a cost over one of them; and the optimizers `SteepestDescent`, `ConjugateGradient`, `TrustRegions`, `ParticleSwarm` and
  `NelderMead`. The cost is a saved `mojolearn.ops` program: its gradient and Hessian are formed from it. A batch of starting points or of
  parameters is minimized at once on the device.
- In a recorded `Session` every operation of a manifold has a gradient in its arrays, and a minimum has one in the parameters of its cost, by
  the implicit-function rule.

### Random variates of any density

- **`stats.sampling`** has SciPy's samplers: `NumericalInversePolynomial` and `NumericalInverseHermite` (a fast quantile function of a
  density or of a distribution function, with `ppf`, `rvs`, `qrvs` and `u_error`), `FastGeneratorInversion`, `TransformedDensityRejection`,
  `SimpleRatioUniforms`, `RatioUniforms`, and `DiscreteAliasUrn` and `DiscreteGuideTable` for a list of probabilities. The density is a
  distribution of `mojolearn.stats` or a saved `mojolearn.ops` program, and one seed gives the same draws on every device.
- **`stats.sampling.numerical_inverse_ppf`** inverts a density in one call with gradients in the probabilities, the shape parameters, `loc`
  and `scale`: draws of a distribution that a recorded program can learn.

### Estimator parameters that were refused

- **`LogisticRegression` and `LogisticRegressionCV`** take `solver='newton-cg'` and `solver='newton-cholesky'`, Newton's method for the l2
  penalty or none, for two or more classes and with sample weights (and in `LogisticRegression` a sparse `X`), and `dual=True` with
  `solver='liblinear'` and the l2 penalty. They take `solver='sag'`, and `solver='saga'` now runs SAGA, where it ran L-BFGS or OWL-QN: one
  row after another in an order drawn from `random_state`, so it is slower than those on a GPU and its answers change within `tol`.
  Both stop, as in scikit-learn, by the change of the coefficients alone, and a fit that reaches `max_iter` gives its warning.
  `LogisticRegression(solver=None)` leaves the choice to the library, for every penalty: L-BFGS, or OWL-QN for an l1 part. A parsnip
  `logistic_reg(mixture = )` and a `LogisticRegressionPropensityModel(penalty='l1')` are fitted so.
- **`SpectralClustering`** takes scikit-learn's other kernel names as its `affinity`: `'linear'`, `'poly'` / `'polynomial'`, `'sigmoid'`,
  `'laplacian'`, `'cosine'`, `'chi2'` and `'additive_chi2'`, with `gamma`, `degree` and `coef0`, in `fit`, `predict`, saved models and
  the gradient of `embedding_`. Rows between which the kernel is negative are refused.
- **`RandomSurvivalForest`** takes `min_weight_fraction_leaf`, `warm_start` and `low_memory`, with scikit-survival's meaning.
- **`HighlyVariableGenes`** takes `flavor='seurat_v3_paper'`, and **`CSP`** `restr_type='whitening'`.
- **`RandomForestClassifier`** and **`ExtraTreesClassifier`** take `class_weight='balanced_subsample'`, for a `y` of several outputs too.
- **`Ridge`**, **`RidgeClassifier`** and **`linear_model.ridge_regression`** take `solver='sag'` and `'saga'`, stochastic average gradient steps in
  an order drawn from `random_state` (with `return_intercept=True` too, for `'sag'`); `Ridge` takes `devices` beside every solver.
- **`DBSCAN`** and **`cluster.dbscan`** take every metric of `pairwise_distances` (`'chebyshev'`, `'canberra'`, `'hamming'`, `'haversine'` and
  the rest), with its keywords in `metric_params`.
- **`AgglomerativeClustering`** and **`FeatureAgglomeration`** take cuML's `connectivity='knn'`, and `metric='seuclidean'`, `'mahalanobis'`,
  `'haversine'`, `'nan_euclidean'` and `'sokalmichener'`. Their metrics from `'sqeuclidean'` to `'yule'`, which every fit refused, fit now.
- **`NearestNeighbors`**, the `KNeighbors*` and the `RadiusNeighbors*` estimators take `metric='hamming'`, `'dice'`, `'rogerstanimoto'`,
  `'russellrao'`, `'sokalsneath'` and `'yule'`, and every one of them cuML's `algorithm='rbc'`.
- **A radius search with `algorithm='brute'`** compares every row on a GPU, where it ran the random ball cover that `'rbc'` names and `'auto'`
  still takes; `execution_` says which of them ran. The neighbors are the same.
- **`Ridge`**, **`RidgeClassifier`** and **`linear_model.ridge_regression`** give scikit-learn's `ConvergenceWarning` when `solver='sag'` or
  `'saga'` reaches `max_iter`. The class is `mojolearn.exceptions.ConvergenceWarning`, a `UserWarning`, and `Ridge(positive=True)`,
  `GraphicalLasso`, `Birch` and `NMF` give their warnings of that kind by it too.
- **`LogisticRegressionCV`** fits `'newton-cg'`, `'newton-cholesky'`, `'sag'` and `'saga'` on each fold's training rows alone.
- **`GradientBoosting`** takes CatBoost's `score_function='SolarL2'`, `'LOOL2'` and `'SatL2'` with `use_pointwise_searcher=True`.
- **`SelfOrganizingMap`** and **`FlowSOM`** start from well-spread rows with `init=True` (R's `Initialize_KWSP`; `initf='kwsp'` by name).
- **`ARIMA`** takes statsmodels' `trend_offset`, the time of the first observation; `enforce_stationarity=False` and
  `enforce_invertibility=False`, a fit of any autoregressive or moving-average terms, explosive ones too; and
  `concentrate_scale=True`, a search without `sigma2`.
- **`GradientBoosting(grow_policy='Region')`** grows CatBoost's trees of one path: each split is of one of the two leaves
  the last split made. It runs on the CPU as on a GPU.
- **`UMAP(init='tswspectral')`** computes the spectral start as umap-learn's: LOBPCG warmed by a truncated singular value
  decomposition.
- **`UMAP(init='recursive')`** starts from ever coarser graphs made by label propagation, each laid out from the one above
  it, with umap-learn's `recursive_coarsening_ratio`, `coarse_layout_weights` and `coarsen_on_layout_weights`.
- **`GradientBoosting(score_function='SolarL2')`**, `'LOOL2'` and `'SatL2'` score the losses of query groups too.
- **`DBSCAN(prediction_data=True)`** predicts under every metric of `pairwise_distances`.
- **`UnobservedComponents.fit`** takes statsmodels' `cov_type` (`'opg'`, `'oim'`, `'approx'`, `'robust'`, `'robust_approx'`): the covariance
  of the parameters in `cov_params_default` and their standard errors in `bse`.
- **`UMAP`** takes umap-learn's `transform_seed` (default 42), which seeds `transform` in the place of `random_state`: a transform's answer changes; and `metric='canberra'`, `'correlation'`, `'haversine'` and `'braycurtis'`.
  Its neighbor graph is measured by `metric='hamming'`, `'jaccard'`, `'dice'`, `'rogerstanimoto'`, `'sokalmichener'`, `'russellrao'`,
  `'sokalsneath'`, `'yule'`, `'seuclidean'` and `'mahalanobis'` too (`metric_kwds` holds `'sigma'` or `'vinv'`).
  `precomputed_knn=(indices, distances)` takes the place of the fit's own search,
  and `unique=True` fits equal rows as one.
  It takes `disconnection_distance`: a neighbor that far is no edge, and a row without an edge has NaN coordinates. With
  `metric='cosine'` or `'correlation'` the default is 2, umap-learn's, so rows that point opposite ways are no longer joined.

### Resampling with a statistic of your own, and sparse utilities

- **`stats.bootstrap`, `stats.permutation_test`, `stats.monte_carlo_test` and `stats.power`** take a saved `mojolearn.ops` program for the
  statistic or the test (`optimize.UserObjective`), of as many samples as it takes, evaluated for all the resamples side by side on the
  device. In a recording Session the first three carry gradients through it. `PermutationMethod`, `MonteCarloMethod` and `BootstrapMethod`
  are in `stats` too, where SciPy has them.
- **`sparse`** has `issparse`, `get_index_dtype`, `safely_cast_index_arrays` and `expand_dims` (of a vector); `sparray`,
  `spmatrix`, `isspmatrix`, `isspmatrix_csr` and the six like it (in Python; in R `inherits(x, "spmatrix")` and `sparse$isspmatrix(x)`, in
  Julia `x in Sparse.spmatrix` and `Sparse.isspmatrix(x)`, in MATLAB `mojolearn.sparse.spmatrix(x)` and `isspmatrix(x)`); and, in
  Python, `SparseWarning` and `SparseEfficiencyWarning`.
- **`sparse.linalg.splu_solve(..., factor=lu)`** solves with the object that `splu`, `spilu` or `factorized` returned: the order in which
  the rows are solved is found by the first solve and kept with that object for the next ones.
- **SciPy's errors and warnings by name**: `sparse.linalg.ArpackNoConvergence` and `MatrixRankWarning`, `cluster.vq.ClusterError`,
  `sparse.csgraph.NegativeCycleError`, `optimize.NoConvergence` and `OptimizeWarning`, `spatial.QhullError`,
  `integrate.IntegrationWarning` and `ODEintWarning`, `signal.BadCoefficients`, `io.MatWriteWarning` and `io.wavfile.WavFileWarning`.
  Each is still the class it was before (`ValueError`, `RuntimeError`, `UserWarning`). `io.wavfile.read` now warns of a file that ends
  early and of a part it does not understand. `linalg.solve` and `linalg.inv` give a `linalg.LinAlgWarning` for an ill-conditioned
  matrix, and `cluster.hierarchy.linkage` and `optimal_leaf_ordering` a `cluster.hierarchy.ClusterWarning` for a distance matrix that was not
  condensed, as `is_valid_linkage` and `is_valid_im` do with `warning=True` for each condition that a matrix breaks.
- **`fftpack`'s operators have gradients in their own numbers** (`h`, `a`, `b` and `period`), and `stats.permutation_test` and
  `stats.monte_carlo_test` of a saved program have them along an axis.

### Gradients of searches, tables and optimizer steps

In a recorded `Session`, with the choices a call makes (which rows are nearest, which are kept, who is at risk) held as they are:

- **Optimizers**: `step_functional(params_and_grads)` (one list: the parameters, then their gradients), new on every optimizer, answers the parameters after one step and carries the gradient in
  the parameters, the gradients and the settings given as tensors (`lr`, `betas`, `weight_decay`, ...); `Lion`'s, a sign, in the parameters,
  `lr` and `weight_decay`. `GradScaler.scale` has a gradient too.
- **Nearest rows**: the distances of `IVFIndex`, `IVFSQIndex`, `IVFPQIndex`, `IVFRaBitQIndex` and `CagraIndex`, `refine`, `knn_graph`,
  `neighbors_graph` and `spatial_neighbors`, and the cells `KNNImputer` fills.
- **Fitted estimators**: the codes and distances of `SelfOrganizingMap` and `FlowSOM`, the quality of a `Louvain` or `Leiden` partition,
  `HighlyVariableGenes`' tables, `TfidfTransformer`'s weights, `SCVI`'s latent mean, `CategoricalNB` in the sample weights, `DARTRegressor` in the
  targets, `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier` in the sample weights and the regressor's targets, `OneVsOneClassifier`'s decisions, `SplitConformalClassifier`'s scores, and the curves of `KaplanMeierFitter` and `AalenJohansenFitter`
  in the weights.
- **Scores under shuffles**: `inspection.permutation_importance` and the scores of `model_selection.permutation_test_score`.
- **Functions**: `causal.uplift_curve` and `causal.qini_curve` in the outcomes, `causal.trim_propensity`, the log-rank tests, `survival.add_covariate_to_timeline`,
  `woe_transform`, `scorecard_score`, `ecg.hrv_time_domain`, `covariance.fast_mcd`, `sparse.linalg.spilu`, `optimize.bracket`,
  `optimize.line_search`, `optimize.quadratic_assignment`, `resample.monte_carlo_integrate`, `nn.init.calculate_gain`, and `medimg`'s registrations
  and surface distances.

### Gradients of distributions and tests

- In a recording Session the densities that are a sum or an integral carry gradients in `x`, `loc`, `scale` and their real shapes:
  `stats.landau`, `stats.levy_stable`, `stats.ksone`, `stats.kstwo` and `stats.studentized_range`; so do the masses of `stats.zipf` and
  `stats.zipfian` in `a`, and every function of `stats.nchypergeom_wallenius` in `odds`.
- **The distribution objects** (`stats.Normal`, `Uniform`, `Logistic`, `Binomial`, `Mixture`, `rv_histogram`, `rv_discrete`) carry gradients
  through their methods in the arguments and in the numbers they were made of, and `stats.Covariance` in its points and its factor.
- `stats.fit`, `goodness_of_fit`, `bootstrap`, `dunnett`, `epps_singleton_2samp`, `false_discovery_control`, `multipletests`,
  `wasserstein_distance_nd`, `sobol_indices`, `multivariate_t.cdf`, `estimated_cdf`, `ecdf_confidence_interval`, `quantile_test`, `binomtest`,
  `poisson_means_test`, `monte_carlo_test` and `permutation_test` carry gradients in their data or in the probability or rate they test;
  `tukey_hsd` carries them in its samples with `equal_var=False` too. Where an answer steps or has a corner (equal p-values, a count, weights
  a transport meets exactly) the backward is refused and says why.
- The gradient of `stats.<distribution>.fit` and of `stats.fit` in the data is refused where the likelihood is flat in any of its free
  parameters, not only in the one that is asked.

### Gradients of more scientific functions

In a recorded session these answers now carry gradients in the arrays they are made from:

- **`integrate`**: `quad`, `dblquad`, `tplquad`, `nquad`, `quad_vec`, `cubature`, `fixed_quad`, `tanhsinh`, `nsum` and `qmc_quad` in their
  limits and in the integrand's own numbers; `solve_bvp` in its mesh; the steps of `RK45`, `RK23`, `DOP853`, `Radau`, `BDF` and `LSODA`,
  `ode`, `complex_ode`, dense outputs and `OdeSolution`.
- **`linalg`**: `eig`, `eigvals`, `schur`, `qz`, `ordqz`, `hessenberg`, `ldl`, `cossin`, `rsf2csf`, `cdf2rdf`, `expm_cond`,
  `clarkson_woodruff_transform`, and the products of rounded operands, whose rounding passes a gradient through as a cast does.
- **`spatial`**: the volume, area and equations of a `ConvexHull`, the vertices of `Voronoi` and `SphericalVoronoi`, `HalfspaceIntersection`,
  the distances a `KDTree` finds, `RotationSpline`, and the counting distances (`jaccard`, `dice`, ...) in their weights.
- **`ndimage`**: the filters of your own program (`generic_filter`, `generic_filter1d`, `vectorized_filter`, `generic_laplace`,
  `geometric_transform`, `labeled_comprehension`), and the Euclidean distance transforms in `sampling`.
- **`interpolate`**: `splprep`, `make_splprep`, `bisplrep`, `sproot`, `approximate_taylor_polynomial` and the gradients' own functions.

### Finding an operation

- **`catalog.search`** finds the library's operations by words, and by what they can do: `device=`, `mode=`, `differentiable=`,
  `composable=`, `kind=`, `domain=`, or any facet by name with `facets=`.
- **`catalog.describe`** answers one operation's signature, parameters, returns, devices, modes, restrictions and tests as JSON, and with
  `language=` how that language imports and calls it. **`catalog.example`** answers a program to start from. `see_also` names the other
  operations for the same problem, and `optimize.UserObjective`'s entry lists every operation that a solver's program may hold.
- **`catalog.installed`** says which build is installed and whether its catalog is of the same build, and **`catalog.portability`** which
  saved models, programs and checkpoints move between languages, devices, vendors and versions.
- The same five are commands: `python -m mojolearn search`, `describe`, `example`, `installed` and `portability`, with `--json`.
- **`describe` says what a call must satisfy as data**: a number's range, an array's rank and the types it is converted from, the axes that
  must have one length, and, argument by argument, whether it has a derivative, of which order, or why not. `search` filters by what an
  operation takes and answers (`facets='takes_program,answers_array'`).
- **`catalog.validate`** judges a plan of several operations, given as JSON with the inputs' shapes, before it is written: which step does not
  fit, and what would. **`catalog.solvers`**, also the command `solvers`, ranks the optimizers that fit a problem with the properties you name,
  and says why each other one does not.
- **A plan may name what a session calls**: its own operations (`matmul`), an object's methods by their paths (`bayesopt.posterior`), and the
  `object` a method is called of, whose fitted columns are then judged. `describe` states more shapes and ranges, and eight new recipes join
  families: a constrained acquisition, a quadratic program behind a layer, identification then control, uncertain finite elements and others.
- **`Program.inspect(explain=True)`** says of each operation where it runs, the shape and bytes of its value, what it reads back to the host
  and which optimization rewrites it, and the most memory the values hold at one time. The problems of `Program.validate` name alternatives.
- **`Program.validate` states the memory a program needs before it runs**, of a run or, with `training=True`, of a training step with its
  gradients, and refuses a program that an NVIDIA or AMD GPU cannot hold; on an Apple GPU, which shares the machine's memory, it states the
  bytes alone. Operations that work in batches take smaller ones where the device has less memory free, with the same answers.

### Errors and positions

- **Every error has a stable identifier** beside its words (`INVALID_ARGUMENT`, `NOT_FITTED`, `UNSUPPORTED_GRADIENT`, ...), with the
  operation, the argument and what is supported: `e.code` and `e.details` in Python, the same fields in every language. Warnings
  have them too: a fit that stopped early says `NOT_CONVERGED`. An error also says the value given, the accepted word nearest to it
  (`gpu` for `'gpuu'`) and the operation to call instead, where there is one: `given`, `nearest` and `instead`.
- **SciPy's own error classes keep their names**: `stats.sampling.UNURANError` (a density no sampler can be made of),
  `odr.OdrError` (`restart` before `run`) and `stats.FitError`, which had reached its caller as a `ValueError`.
- In Julia, R and MATLAB, which count from 1, the positions that graph, neighbour, assignment, sparse and image functions take and
  answer count from 1 too.

### Language models

- **`LanguageModelTrainer` starts from a seed**: with `parameters` left out, `random_state=` draws the starting
  parameters, the same on every GPU and on the CPU.
- `models.CausalLM`, its decoding state and `models.Tokenizer` describe themselves in one line: `to_text()` in every
  language, `repr()` and `print()` in Python.

### Stochastic differential equations

- **`sde.sdeint`** solves dy = f(t, y) dt + g(t, y) dW for a drift and a diffusion of your own, given as saved `mojolearn.ops`
  programs, many paths at once: `euler`, `milstein` and `srk` in Ito's sense, `midpoint`, `heun`, `euler_heun` and `milstein` in
  Stratonovich's, for diagonal, scalar, additive, commutative and general noise, with fixed or adaptive steps. The names follow
  torchsde. The Brownian path is a function of the seed and the time, so another step length asks the same path.
- **`sde.brownian_interval`** answers that path over any intervals, and **`sde.sdeint_vjp`** the gradient of a solve in its start and
  its parameters; a recorded `sdeint` has it as its derivative.

### Files, constants and coordinates for plots

- **`io`** reads and writes the files of `scipy.io` in every language: `mmread`, `mminfo` and `mmwrite` (Matrix Market), `loadmat`,
  `whosmat` and `savemat` (MATLAB, versions 4 to 7.3 read, 4 and 5 written), `wavfile.read` and `wavfile.write`, `arff.loadarff` and
  `arff.savearff`, `hb_read` and `hb_write`
  (Harwell-Boeing), and netCDF's classic formats by `netcdf_file` and `netcdf_write`. A file may be given as its bytes.
- **`constants`** has the named constants of `scipy.constants`, the 2022 CODATA values as `physical_constants` with `value`, `unit`,
  `precision` and `find`, and `convert_temperature`, `lambda2nu` and `nu2lambda`, which have gradients in a session.
- **`spatial.delaunay_plot_2d`**, **`convex_hull_plot_2d`** and **`voronoi_plot_2d`** answer the lines SciPy draws, and
  **`inspection.decision_boundary_grid`** the grid of a decision boundary, as arrays for a plotting library, with gradients in a session.

### Finite elements

- **`mojolearn.fem`** assembles forms over meshes on the device, a cell a thread: `fem.assemble_matrix` (`'mass'`, `'stiffness'`,
  `'advection'`, `'elasticity'`, `'robin'`) answers a csr matrix, `fem.assemble_vector` (`'source'`, `'neumann'`) a vector, and
  `fem.assemble_operator` the same form as a `LinearOperator` with no matrix of the mesh made. Lagrange elements of degree 1 and
  2 on intervals, triangles, quadrilaterals, tetrahedra and hexahedra; coefficients as one number, a number a cell or a vertex,
  or a saved `mojolearn.ops` program of the place. The entries that meet in one place are added in one fixed order, so a matrix
  is the same bits on the CPU and on every GPU.
- Meshes are arrays: **`fem.create_interval`**, **`fem.create_rectangle`**, **`fem.create_box`** and **`fem.create_mesh`** answer
  points, cells and the boundary's facets with their tags; **`fem.refine`** halves every edge; **`fem.function_space`** numbers the
  nodes of an element; **`fem.locate_dofs`** finds the unknowns on tagged facets; **`fem.quadrature`** and **`fem.tabulate`** answer
  a cell's Gauss rule and an element's functions.
- **`fem.dirichlet_bc`** holds unknowns of an assembled system at values and keeps a symmetric matrix symmetric.
- The points of a refined mesh, of a function space and of a generated grid carry gradients in the points they are made from, so a shape is
  differentiated through its refinement.
- In a recording Session an assembled matrix and vector carry gradients in the coefficients, the source, the mesh's points and a
  program's numbers (**`fem.assemble_vjp`**), and a constrained system in the held values; with the solvers' own rules that is the
  gradient of a solution through the solve.
- Weak forms of your own, linear or not: **`fem.assemble_residual`** takes saved programs that answer the coefficients of the test function and of its
  gradient, over cells, over tagged boundary facets and over the facets between cells. **`fem.assemble_jacobian`** is its derivative as a csr matrix,
  **`fem.residual_jvp`** and **`fem.residual_vjp`** its products with no matrix made; no derivative is written by hand.
- **`fem.solve`** solves such a form by Newton's method with a sparse factorization or a Krylov solver on the products, preconditioned by a second form
  where one is given; its solution carries gradients in the held values, fields, args and the mesh by one adjoint solve (**`fem.solve_vjp`**).
- The iterative solves of `fem.solve`, `fem.solve_vjp` and `integrate.solve_ivp`, and `optimize.lsq_linear(lsq_solver='lsmr')`, take right sides of any
  size their numbers hold, as the solvers of `sparse.linalg` do; `fem`'s also take a matrix of any size, and `optimize.root(method='krylov')` a function of
  very small or very large values.
- Elements of degree 3 on simplices, mixed spaces such as Taylor and Hood's, discontinuous elements, curves and surfaces in space, and cells of curved
  geometry.
- **`fem.estimate_error`** (the equation's residual, or a recovered gradient), **`fem.mark_cells`** and `fem.refine` with `marked` refine a mesh where it is
  needed and keep neighbours face to face; **`fem.evaluate`** reads a solution at any places, the nodes of the finer mesh among them.
- An adaptive computation has a gradient: through solve, estimate, mark, refine and the next solve, with the marked cells held. `fem.mark_cells(...,
  return_margin=True)` says how far the choice of cells is from another one. The estimate has its own gradient, in the solution, the equation's data and the
  mesh (**`fem.estimate_error_vjp`**), for nonlinear forms too; the points of `refine`, `function_space` and the mesh makers have theirs in float64 as in
  float32 (**`fem.points_vjp`**).
- **`fem.read_mesh`** and **`fem.write_mesh`** read and write Gmsh's `.msh` and legacy VTK files.

### Convex optimization layers

- **`cvxlayers.cone_program`** solves a convex program over equations, inequalities and second-order cones, a batch at a time on the
  device, and its solution carries gradients in the program's own data: in a recording Session a loss reaches the cost and the
  constraints. **`cvxlayers.quadratic_program`** is OptNet's layer, **`linear_program`** a linear program with a small quadratic term,
  **`constrained_least_squares`** and **`project_polytope`** two common programs by name. **`cvxlayers.cone_program_vjp`** is the
  gradient itself. A problem whose solution has no derivative says so in its answer and is refused in the backward.
- **`cvxlayers.sparsemax`** and **`project_simplex`** are exact projections with gradients, and **`nn.Sparsemax`**
  (`Sequential.sparsemax`) is the layer.

### Orthogonal polynomials

- **`special.legendre`**, `chebyt`, `chebyu`, `chebyc`, `chebys`, `jacobi`, `laguerre`, `genlaguerre`, `hermite`, `hermitenorm`,
  `gegenbauer`, `sh_legendre`, `sh_chebyt`, `sh_chebyu` and `sh_jacobi` answer the polynomial as a value: called with points it
  gives the values, and it holds its coefficients, its Gauss rule, its interval and its norm.
- **`special.poly1d`** is a polynomial from coefficients or zeros, with NumPy's arithmetic, `deriv`, `integ`, `polydiv`, `r` and
  `order`, and with `compose`, `coefficient`, `equal` and an orthogonal polynomial's `weight_func`. Values, arithmetic, division,
  composition and roots have gradients in a session.
- `special.eval_jacobi`, `eval_sh_jacobi`, `eval_gegenbauer` and `eval_genlaguerre` take `derivative=` for the derivative in a
  parameter, and their gradients in a session reach the parameters (`assoc_laguerre`'s its order `k`).

### Algebraic multigrid

- **`sparse.linalg.ruge_stuben_solver`** and **`sparse.linalg.smoothed_aggregation_solver`** make a multigrid hierarchy of a sparse
  matrix: `solve(b)` by V, W or F cycles, alone or with `accel='cg'`, `'gmres'`, `'bicgstab'` or `'minres'`, and
  `aspreconditioner()` for every solver of `sparse.linalg`. The levels are made on the device, the same on every one.
- **`sparse.linalg.multigrid_solve`** solves in one call, and a recorded one has its gradient in `b` and in the matrix' stored values.
  In a session on a GPU a hierarchy stays on the device once it is made, and every solve and product reads it there.
- `cg` and `minres` refuse a multigrid cycle that is not symmetric as their preconditioner.
- **`eigen_solver='amg'`** of `SpectralEmbedding`, `SpectralClustering`, `manifold.spectral_embedding` and
  `cluster.spectral_clustering`: LOBPCG preconditioned by a smoothed aggregation cycle of the graph's Laplacian, as in scikit-learn.

### Sparse matrix types

- **`sparse.csr_array`**, **`csc_array`**, **`coo_array`**, **`bsr_array`**, **`dia_array`**, **`dok_array`** and **`lil_array`**, and the
  `_matrix` spellings: conversion between every pair, `dot`, `matmul`, `add`, `multiply`, `select`, `sum`, `max`, `diagonal`, `reshape` and
  the other methods of SciPy's types, computed on the device with the same bits on every one. In Python the operators and `A[rows, columns]`
  are those methods. A matrix is taken wherever a sparse matrix is: an estimator's `X`, the solvers, the functions of `sparse`.
- Comparisons, `argmax`, `argmin`, `nonzero`, `asformat` and the functions of each number (`sin` to `sqrt`) are methods too. The older
  `_matrix` spellings read `*` as the matrix product and `**` as the matrix power, as SciPy's do.
- Inside a session a sparse matrix' arrays stay on the device from one operation to the next: conversions, products, arithmetic, reductions,
  slices, stacks and Kronecker products copy nothing to the host and back.
- A `dia` or `bsr` matrix multiplies by its own kernel, and `sparse.linalg.aslinearoperator` of one keeps it inside a solver.
- A recorded product, conversion, sum or choice of rows has its gradient in the stored numbers, the pattern fixed.

### Optimizers and quadratures on tensors

- `minimize`'s COBYLA, COBYQA and SLSQP with constraint programs, `tanhsinh`, `nsum`, `fixed_quad` and `qmc_quad` keep a session's arrays on
  the device. `interpolate.ppoly`'s check of breakpoints that lie on a GPU ran another launch's arithmetic and is repaired.

### Differential-algebraic equations

- **`dae.solve_dae`** solves F(t, y, y') = 0, or M(t, y) y' = f(t, y) with a singular mass matrix, for systems of index 1, by
  `Radau` or `BDF`, with `solve_ivp`'s keywords: events, dense output, times to answer at, many initial states at once. The
  Jacobians are the exact derivatives of the saved `mojolearn.ops` programs. A start that does not satisfy the equations is
  corrected first, and a system of higher index is refused in words.
- **`dae.consistent_initial_conditions`** is that correction by itself. **`dae.solve_dae_vjp`** and
  **`dae.consistent_initial_conditions_vjp`** are the gradients in the start and the parameters; a recorded call has them as its
  derivative.

### Delay differential equations

- **`dde.solve_dde`** solves y'(t) = f(t, y(t), y(t - tau_1), ..) for a right-hand side and a history of your own, given as saved
  `mojolearn.ops` programs, with constant delays or delays that a program answers from the time and the state: `RK45`, `RK23` and
  `DOP853` with `integrate.solve_ivp`'s step control, events and result. Steps end on the times at which the solution's derivatives
  jump. Many trajectories at once, each with its own start, parameters or history.
- **`dde.solve_dde_vjp`** answers the gradient of a solve in its start, its parameters and its history's parameters; a recorded
  `solve_dde` has it as its derivative.

### Neural controlled differential equations

- **`cde`** follows torchcde's names. `natural_cubic_coeffs`, `hermite_cubic_coefficients_with_backward_differences` and
  `linear_interpolation_coeffs` (with `rectilinear`) make a path from a series with missing values; `CubicSpline` and
  `LinearInterpolation` hold one, answer `evaluate` and `derivative`, and are what `cdeint(X, func, z0, t)` takes.
- **`cde.cdeint`** solves dz = f(t, z) dX for a matrix f of your own, a saved `mojolearn.ops` program: `RK45`, `RK23` and `DOP853` with step
  control, `euler`, `midpoint` and `rk4` with fixed steps, many paths at once. Its gradient, in the start, the parameters and the
  path, is the exact derivative of the steps taken, or with `adjoint='continuous'` that of the adjoint equations, which keep no step
  (`cde.cdeint_vjp`).
- **`cde.logsig_windows`** answers the log-signatures of a series over windows, for long series, with their gradient.
- **`cde.NeuralCDE`** is a ready model for irregularly sampled series: `NeuralCDE(input_channels, hidden_channels,
  output_channels).fit(coeffs, y).predict(coeffs)`, fitted on the device. The weights a fit ends with have a gradient in the first
  weights, the paths and the targets, through every step (`cde.neural_cde_fit_vjp`).

### Orthogonal distance regression

- **`odr`** fits a model of your own, given as a saved `mojolearn.ops` program, to data with errors in both variables, with SciPy's names:
  `Data`, `RealData`, `Model`, `ODR(...).run()` and its `Output`, the function `odr.odr`, and the ready models `unilinear`, `quadratic`,
  `exponential`, `multilinear` and `polynomial`. Explicit and implicit models, weights and covariances of both variables, parameters
  and abscissas held fixed, ordinary least squares by `set_job(fit_type=2)`. The derivatives are exact, or by differences where `stpb`,
  `stpd` or `ndigit` is given. A restart goes on from the last run's `work` to the word. The fit is in float64 on every device,
  and its work grows with the number of observations, not with its square.
- **`odr.odr_vjp`** answers the gradient of a fit in its data, its weights and the model's further numbers; a recorded `odr.odr` has it as
  its derivative.

### Control

- **`control.lqr`**, **`dlqr`**, **`lqe`**, **`dlqe`**, **`ctrb`**, **`obsv`**, **`gram`**, **`c2d`**, **`series`**, **`parallel`**, **`feedback`**,
  **`poles`**, **`zeros`**, **`margin`** and **`minreal`** are python-control's functions over the matrices of a system. They run on the device where the matrices lie,
  and each but `minreal`, which chooses states by a rank, has its gradient: a regulator can sit inside a training step, a margin in its loss.
- **`control.ilqr`** plans the controls of least cost over a horizon, for a plant and a cost of your own given as saved `mojolearn.ops` programs, by
  iLQR or differential dynamic programming, with bounds on the controls and many problems at once.
- **`control.MPC(dynamics, cost, u_init, ...)`** is a model predictive controller: `step(x)` answers the control to apply and starts the next plan from
  the last, and `simulate(x, n_steps)` runs the closed loop. **`control.LinearMPC`** is the same for a linear plant, with bounds on the states too.
- Plans, their costs and closed loops carry gradients in the start, in the bounds and in the programs' numbers (`control.ilqr_vjp`, `control.mpc_simulate_vjp`), so the parameters
  of a cost or of a plant can be learned from what the controller does. The recipe `learn_control_cost` does that.

### Numerical differentiation

- **`differentiate.derivative`**, **`differentiate.jacobian`** and **`differentiate.hessian`** are `scipy.differentiate`'s, for a function given
  as a saved `mojolearn.ops` program: finite differences of an order of your choice, with a step that shrinks until the error
  estimate meets the tolerance, for many points at once, each stopping by itself. They run in 64-bit arithmetic on every device, and
  answer SciPy's fields (`df` or `ddf`, `error`, `success`, `status`, `nit`, `nfev`, `x`). A recorded call has its derivative in `x`
  and in `args`.
- **`differentiate.check_gradient`** sets the gradient that automatic differentiation gives beside the numerical one and answers the
  difference, number by number. **`differentiate.difference_vjp`** answers the gradient of the three in their inputs.

### Many roots and minima at once

- **`optimize.elementwise`**, as SciPy's `scipy.optimize.elementwise`: `find_root` and `find_minimum` by Chandrupatla's methods, and
  `bracket_root` and `bracket_minimum`, which find where to start, for a function of one variable given as a saved `mojolearn.ops`
  program. The starting points and the function's parameters are arrays that broadcast, and every element is a problem of its own,
  a thread of its own on the GPU, in float32 or float64: its result does not depend on the others.
- **`optimize.elementwise.find_root_vjp`** and **`optimize.elementwise.find_minimum_vjp`** are the gradients of the roots and the
  minima in the parameters; a recorded `find_root` or `find_minimum` has them as its derivative, so a model can be trained through
  one.

### Linear operators

- **`sparse.linalg.LinearOperator`** is a matrix given by its products, as SciPy's, with saved `mojolearn.ops` programs for
  `matvec` and `rmatvec`. Every solver and eigensolver of `sparse.linalg` takes one where it takes a matrix, the preconditioner
  included, and runs its products on the device without making the matrix. Operators add, multiply, scale, take powers and
  transpose; `block_diagonal`, `kronecker`, `identity`, `diagonal` and `aslinearoperator` make others.
- A recorded solve has its gradient in the right side and in `args`, the numbers of the operator's programs; the eigenvalues and
  singular values have theirs in `args`.

### Interpolative decompositions

- **`linalg.interpolative`** is SciPy's module of that name: `interp_decomp` writes a matrix in a few of its own columns, to a rank or
  to a precision, `svd` makes singular values of that, and `estimate_rank`, `estimate_spectral_norm` and
  `estimate_spectral_norm_diff` measure a matrix by its products; `reconstruct_matrix_from_id`, `reconstruct_interp_matrix`,
  `reconstruct_skel_matrix` and `id_to_svd` go back. Real and complex matrices, and linear operators, on the device; the random
  sketches have the same draws on every one.
- A recorded `interp_decomp` has the gradient of `proj` in the matrix at the columns chosen; the reconstructions, the singular values
  and the norms have theirs, for real and complex matrices.

### Bayesian optimization

- **`bayesopt`** finds the best value of a function that is costly to evaluate, with BoTorch's names. `BayesOptimizer` is asked for
  points and told their outcomes, for an experiment that runs anywhere; `bayes_opt` runs the loop on a saved program. Outcome
  constraints, points that are still running and several points at a time are served.
- **`bayesopt.SingleTaskGP`** is the process (Matérn 5/2 or RBF with a lengthscale a variable, one or several outcomes, noise
  fitted or given), and `optimize_acqf` and `optimize_acqf_discrete` find the best points of `ExpectedImprovement`,
  `LogExpectedImprovement`, `ProbabilityOfImprovement`, `UpperConfidenceBound`, `PosteriorMean`, the two constrained ones,
  `KnowledgeGradient`, `qExpectedImprovement`, `qLogExpectedImprovement`, `qUpperConfidenceBound` and
  `qNoisyExpectedImprovement`. In a recording Session gradients pass
  through a posterior and an acquisition function to the points, and on through the fit to the data; `optimize_acqf` and `suggest`
  carry one through the point they find.

### Reinforcement learning

- **`rl`** trains agents by their Stable-Baselines3 names: `DQN` (with `double_q`, `dueling` and `prioritized_replay`), `A2C` (with
  `baseline=False`: REINFORCE), `PPO`, `DDPG`, `TD3` and `SAC`, each with `learn`, `predict`, `evaluate`, `get_parameters` and
  `set_parameters`. The learning rate may follow a schedule of `optim.lr_scheduler`. The same seed gives the same trajectories and the same
  learned weights on every run and every device. Any number of environments step together in one launch.
- **An environment is a program of your own** (`rl.Env`: saved programs of the dynamics, the reward, the first state, the end and what is
  seen, which may call functions of the library), or a ready one by its Gymnasium name (`rl.make('CartPole-v1')`, `Pendulum-v1`,
  `MountainCar-v0`, `MountainCarContinuous-v0`). An environment outside the library is served by `predict` and `observe`.
- **`rl.APG`** trains a policy by the exact gradient of the rewards, back through the environment's own programs.
- **`rl.value_iteration`**, `policy_iteration` and `policy_evaluation` solve a given decision process, and `QLearning`, `SARSA` and
  `ExpectedSARSA` learn one from its transitions, by n-step targets and, with `planning_steps`, as Dyna-Q. `gae`, `discounted_returns`,
  `td_target`, `ppo_loss` and `polyak_update` are functions of their own, with gradients in a recording Session, for agents whose networks are
  your own.

### Bandits

- **`bandits`** chooses among arms and learns from what they earn. `suggest` answers the arms of many rounds at once and the
  probability of each, `observe` takes the rewards, `best` the best arm so far. Without contexts: `EpsilonGreedy`, `UCB` (UCB1,
  UCB1-Tuned, KL-UCB), `BernoulliTS`, `GaussianTS`, `SoftmaxExplorer`, `EXP3` (and EXP3-IX), `EXP4` and `GradientBandit`; with
  them `LinUCB`, `LinTS` and `LinGreedy`, disjoint or hybrid, and `LogisticUCB` and `LogisticTS`. The same seed takes the same arms on
  every device.
- **`bandits.estimate_policy_value`** values a policy from rounds another one chose in, by inverse propensity scoring, self-normalized,
  by the direct method or doubly robust, with its standard error. In a recording Session its value has a gradient in the policy's
  probabilities, so a network is trained as a policy by it. `choose_arms` makes a policy of any model's predictions, and
  `cumulative_regret` is the curve policies are compared by.
- **A bandit policy is differentiated through what it learns:** `bandits.observe` carries gradients in the rewards, the record before, the
  contexts, the arms' features, EXP4's advice and the propensities, `arm_scores` in the record and the contexts, and `arm_probabilities`
  and `suggest` in the record and the advice.

### Gradients through implicit solves

- **A loss on a model fitted inside a recording session differentiates through the fit** for the fits that solve a
  stationarity condition: `LogisticRegression` (any count of classes, an L2 penalty or none), `PoissonRegressor`, `GammaRegressor`,
  `TweedieRegressor`, `Ridge` and `LinearRegression` with `sample_weight`, `Lasso` and `ElasticNet` on their active
  set, and `KernelRidge` with a linear, rbf, poly or sigmoid kernel. The gradient reaches the training rows, the
  targets and the sample weights, through the predictions and through `coef_` and `intercept_`, by the implicit
  function theorem at the fitted coefficients (one linear solve with the fit's
  own Hessian), never through the fit's iterations. A fit that stopped early, a singular Hessian and a lasso coefficient
  at the edge of its active set are refused in words before any gradient is written.
  A two-class `LogisticRegression` with an L1 or elastic-net penalty is differentiated on its active set, as a lasso is.
  `SVC.decision_function` (two classes) and `SVR.predict` are differentiated through their fits on the free support
  vectors, with `gamma` a number or `'auto'`.
- **`integrate.solve_ivp` has a gradient by every method**, in `y0`, `args`, `t_span` and `t_eval`. `'Radau'` joins the
  explicit methods: each step is differentiated through its own stage equations with one transposed linear solve,
  with or without `dense_output`. `'BDF'` and `'LSODA'` are differentiated by the continuous adjoint, the adjoint
  equations integrated backward by the same method. The new `adjoint='continuous'` asks for it with any method: its
  gradient is accurate to `rtol` and `atol`, and it keeps none of the solve's steps, so a long integration asked at
  its end is differentiated in a few words of memory. `integrate.odeint` has the same gradient in `y0` and `args`.
  The time of an event and the state there (`t_events`, `y_events`) have gradients too, and so has `y` at `t_eval` beside
  events. The exact derivative of a solver's steps serves a solve of at most 8192 steps; a longer one asks
  `adjoint='continuous'`.
- **A solver's gradient does the work of the gradients that are asked.** `sde.sdeint` and `sde.sdeint_vjp` take
  `checkpoint_every`: every k-th state of a path is kept for the gradient and the others are made again on the same
  Brownian path, so a long solve of many paths holds about the square root of its states; the gradients are the same
  for every value. `pde.heat_backward`, `pde.advection_backward` and `pde.wave_backward` take `u0_only`, which answers
  the gradients in the start fields and the boundary value without keeping any state of the forward; a recorded
  `pde.heat`, `advection` or `wave` uses it when no coefficient's gradient is wanted. The continuous adjoint of
  `integrate.solve_ivp` and `integrate.odeint` integrates the parameters' part only when their gradient is wanted.
- **The linear time-steppers have exact gradients**: `pde.heat`, `pde.advection`, `pde.wave`, `pde.spectral_poisson` and
  `pde.spectral_heat` in their start fields, and `signal.lsim` and `signal.dlsim` in the input of a system of one input
  and one output.
- **Three more settings have gradients in a `Session`**, given as tensors: the penalty `lamb` of
  `signal.whittaker_henderson`, the frequencies `worN` of `signal.freqs` and `signal.freqs_zpk` (and the gain `k`), and `sigma` of
  `ndimage.gaussian_filter`, `gaussian_filter1d`, `gaussian_laplace`, `gaussian_gradient_magnitude` and `fourier_gaussian`, one
  number or one an axis. `signal.whittaker_henderson` is differentiated at any length, with weights too.

### Orbits: the force's constants one a body, and their gradients

- `mu`, `j2`, `r_eq`, `ballistic_coefficient`, `rho0`, `h0`, `scale_height`, `omega` and `g` of `astro.propagate_orbits`,
  `kepler_propagate`, `kepler_to_state`, `state_to_kepler` and `ballistic_trajectory` take one number or an array with one value for
  each body.
- In a recording session each may be a tensor that requires a gradient.

### Estimators fitted on a session's tensors

- **A supervised fit inside a `Session` reads X and y where they lie on an NVIDIA or an AMD GPU**: `LogisticRegression`,
  `LinearSVC`, `LinearSVR`, `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `KNeighborsClassifier`,
  `KNeighborsRegressor`, the naive Bayes classifiers, `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`, and a
  `Pipeline` that ends in one of them after steps that read no y. Labels are coded on the device; the classes alone come back.
- So do the gradient, histogram and DART boostings, the random forests, decision trees and extra trees (a class weight,
  `criterion='absolute_error'` and a boosting's `init=` included), the radius neighbours by brute force, `QNRegressor`,
  the matching-pursuit, multi-task, RANSAC and Theil-Sen regressors and the partial-least-squares models. Early stopping of
  a boosting, a forest's several label columns and a `RANSACRegressor` over a regressor of your own read y on the host.
- Those linear regressors refuse a NaN or an infinity in X or y, as scikit-learn does; they fitted one before.
- The kernel SVMs and the searches read a session's X on the device, and y on the host.
- `AgglomerativeClustering` and `FeatureAgglomeration` read a session's sparse `connectivity` on the device.

### Causal learners over any estimator

- **`IPWEstimator`, `DRLearner`, `SLearner`, `TLearner` and `XLearner` take any classifier with `predict_proba` as the
  propensity model and any regressor as an outcome or effect model**: a tree, a `Pipeline`, a `GridSearchCV`. They took
  `LogisticRegression`, `LinearRegression` and `Ridge` alone, and a line's `positive=True` was not read.
- A `set_params` of a fitted causal learner's models waits for the next fit; the fitted one goes on answering.
- **An MLP's `partial_fit` goes on with the optimizer the fit made**, whatever learning rate, momentum or Adam parameter was
  set since, as scikit-learn's does.
- Folds given one by one take row numbers below 0, counted from the end, as every other given fold.

### Imported tree models

- **`ImportedTreeModel` reads XGBoost's linear booster (`gblinear`), models of several targets, one tree a target or
  `multi_strategy='multi_output_tree'`, and `reg:expectileerror` of one expectile or several**; a model whose loss has an output
  transform the file does not describe, a CatBoost loss of the user's own for one, answers its raw scores, leaves and
  contributions and refuses only the transformed answer.
- **A LightGBM `cross_entropy_lambda` model answers a finite value for a raw score above 88.** It answered infinity.
- **CatBoost's `RMSEWithUncertainty` answers the mean and the variance, and `LogLinQuantile` and `SurvivalAft` their raw
  scores**, as CatBoost's `predict` does.
- **`pred_interactions` reads CatBoost models with one-hot and category-statistic splits.** What a split on several
  columns contributes is shared equally among them.
- **`predict` takes the contributions with `iteration_range`, `start_iteration`, `num_iteration` and `missing`**,
  `approx_contribs=True` (Saabas' approximation), `training=True` of an XGBoost model, and `strict_shape=True` with
  `pred_leaf`. The contributions have XGBoost's shapes: an axis of the outputs for a model of several, and the
  interaction values as matrices. They were flat rows.
- **A CatBoost classifier trained on text or real-number labels loads, and `classes_` answers them.** It was refused.
- `DARTClassifier` and `DARTRegressor` take any `num_leaves` a tree over the training rows can use, `num_leaves=-1`
  included, and any number of trees; the product of trees, classes and leaves was bounded.

### One public name for one thing

- **What a class's method computes is the method alone.** The functions that only did a method's work, such as Python's
  `array_astype`, `resident_open` and `logistic_conf_int`, are no longer exported beside `Array.astype`, `resident` and
  the result's `conf_int`. A function that SciPy or scikit-learn has under its own name (`interpolate.splev`,
  `metrics.pairwise_distances`) stays.
- **`gradient=True` at the call of a `RBFInterpolator` or a `CloughTocher2DInterpolator`** answers the derivatives along the
  coordinates in place of the values, in every language.
- **`Rotation.reduce` in Python** takes SciPy's `return_indices`, which adds which rotation of `left` and of `right` was
  taken. The other languages have the function `rotation_reduce` for that.

### Explainers

- **`TreeExplainer` runs the interventional algorithm** (`feature_perturbation='interventional'`, and `'auto'` when
  `data` is given), and with it explains a model's probability or its loss: `model_output='probability'`, `'log_loss'`
  with the labels as `shap_values(X, y)`, and `'predict_proba'`.
- **`shap_values` takes `approximate=True`** (Saabas' approximation) **and `tree_limit`**, which
  `shap_interaction_values` takes too.
- **`TreeExplainer` explains a tree classifier fitted on several label outputs**, one block of class columns an output.
- **`TreeExplainer` explains `GradientBoosting` models fitted with `cat_features` or `one_hot_features`.** The values
  belong to the columns of `X`; a split on a combination of columns is shared equally among them.
- **`KernelExplainer.shap_values` takes `l1_reg`**: `'num_features(k)'`, `'aic'`, `'bic'` or a lasso penalty, as shap's.
  `'auto'`, the default, uses every feature.

### `GradientBoosting` under CatBoost's names

- **CatBoost's parameter names and order**: `GradientBoosting(iterations, learning_rate, depth, l2_leaf_reg)` by
  position, the rest by name, with `loss_function`, `random_seed` and `rsm`. The synonyms CatBoost documents
  (`n_estimators`, `num_boost_round`, `num_trees`, `max_depth`, `random_state`, `eta`, `reg_lambda`, `num_leaves`,
  `min_child_samples`, `colsample_bylevel`, `objective`) are accepted in every language; `get_params` reports
  CatBoost's name, and two names of one parameter are refused. `OrderedRMSE` and `ExperimentalTwoLevelFeatureFreq`
  follow for the parameters they have.
- **A loss's own parameter is written with the loss**, `loss_function="Quantile:alpha=0.3"`, and checked against it:
  `loss_alpha`, `loss_q`, `loss_delta`, `loss_variance_power` and `loss_border` are gone.
- **`predict` answers what CatBoost's does**: the class for a classification loss, the exponential of the raw score for
  `Poisson` and `Tweedie`, the raw score for the rest; `prediction_type` takes `'RawFormulaVal'`, `'Class'`,
  `'Probability'`, `'LogProbability'` and `'Exponent'`. `predict_classes` is gone.
- `min_child_hessian` is `min_child_weight`. `rsm` below 1 (alias `colsample_bylevel`) draws the features anew at each
  split selection, the same on every device for a seed: each level of a `'SymmetricTree'` (one draw the level's leaves
  share) and each leaf of a `'Depthwise'` or `'Lossguide'` tree, with the greedy and the pointwise searcher and under
  `boosting_type='Ordered'`; with feature combinations (`max_ctr_complexity` above 1) a level draws among its own
  candidates, the combinations made for that level included. `feature_fraction` draws them once a tree.
- `monotone_constraints_method` takes LightGBM's `'intermediate'` and `'advanced'` beside `'basic'`: each side of a
  split on a constrained feature is bounded by the other side's value, not their mid-point, and the leaves next to the
  split are bounded and scored again; `'advanced'` holds those bounds for each threshold of each feature. The
  prediction is monotone under all three. Its default is `None`: a method given by name is LightGBM's, with LightGBM's
  gain (a candidate split is scored against what its leaf would gain with no bound), and a fit that names none keeps the
  search it had. The method given with no `monotone_constraints` raises `ValueError`.
- `iterations` is 1000 under every `grow_policy` and `depth` 16 under `'Lossguide'`: fits that left them out give
  other models. `random_strength` not given stays 0 under `'Depthwise'` and `'Lossguide'`, where CatBoost's default is
  1: the noise does not change the chosen splits there except by rounding, and a `'Lossguide'` fit with it grows one
  leaf at a time. Pass `random_strength=1` for CatBoost's default.

### What the scikit-learn boosting classes take at the fit

- **`GradientBoostingClassifier` and `GradientBoostingRegressor` start from an estimator**: `init` takes any regressor
  (for the classifier, any classifier with `predict_proba`), a pipeline or a search included. A copy of it is fitted on
  the training rows, with the fit's sample weights, and every row starts at its prediction, at the fit, in the staged
  methods and at predict time; the copy is `init_` and is saved with the model. `warm_start=True` keeps it.
- **A pipeline on a GPU may end in a boosting that stops early**: `n_iter_no_change` without an `eval_set` was refused
  where the step before left its output on the device.
- **`GradientBoostingClassifier(loss='exponential')`**, AdaBoost's loss for two classes: `predict_proba` is the
  sigmoid of twice `decision_function`. **`GradientBoostingRegressor(loss='huber')`**, its threshold the
  `alpha`-quantile of the absolute residuals taken again at every stage, `subsample` below 1 included.
  **`HistGradientBoostingRegressor(loss='gamma')`**, the gamma deviance under the log link. `loss='quantile'` at the
  levels 0 and 1 is refused in scikit-learn's words.
- **The absolute error and the quantile loss of `GradientBoostingRegressor` and `HistGradientBoostingRegressor` take
  scikit-learn's percentiles**: without `sample_weight` the fit starts at NumPy's median or percentile, between the two
  middle values of an even count, and so do the leaves of `HistGradientBoostingRegressor`; with weights, and in every
  leaf of `GradientBoostingRegressor`, it is the lower value. (Every one was the lower value, the start 1e-6 beside it.)
- **`min_samples_split` and `min_samples_leaf` as fractions of the rows** in the GradientBoosting pair, `1.0` for
  `min_samples_split` included;
  `n_iter_no_change` of any size; `interaction_cst='pairwise'` and `'no_interactions'` and
  `class_weight='balanced'` in the HistGradientBoosting pair.
- **`HistGradientBoostingClassifier(class_weight={label: weight})`**: a dict keyed by class label weighs each row by
  its class's value, times its `sample_weight` when one is given. **A monotone constraint by column name**:
  `monotonic_cst={'name': 1}` of the HistGradientBoosting pair and `monotone_constraints={'name': 1}` of
  `GradientBoosting` are read against the column names of the table the fit is given; a fit without column names, or a
  name the table does not hold, is refused in scikit-learn's words.
- **`shap_values(approximate=True)`** of a `TreeExplainer` whose `model_output` is not `'raw'`: the approximate values of
  the raw scores, as shap answers.
- **`ImportedTreeModel.predict`** of a CatBoost model trained with a loss of the user's own answers its raw scores.
- **`od_type='Wilcoxon'`** in `GradientBoosting`. It and `'IncToDec'` read the root of the held-out mean squared error for
  `RMSE`, `MultiRMSE` and `QueryRMSE`, as CatBoost's do; `'IncToDec'` read the mean itself and could stop a few trees later.
- **`TreeExplainer` without background data over a `GradientBoosting` of symmetric trees**, which was refused: the
  fitted model holds the weight of the training rows of each leaf, as CatBoost's does, and its model file and `model_`
  text carry them. A model saved before is refused in words: fit it again, or pass background data. A symmetric tree,
  an imported CatBoost model's too, is explained with its last split at the root, as shap reads it; values without
  background data of trees whose leaves hold unequal weights differ from before.
- **`monotone_constraints` with `grow_policy='SymmetricTree'`** in `GradientBoosting`, which was refused: CatBoost's
  symmetric trees under its own rule (no split is left out; the leaf values are held to the constraint), for
  CatBoost's losses of one output, the ranking losses included, and `'MultiRMSE'`, whose splits follow the constraint
  and whose leaf values, as CatBoost's, are not held to it (`'MAE'`, `'Quantile'` and `'MAPE'` take
  `leaf_estimation_method='Gradient'` when it is left unset), numeric features beside categorical ones and their
  combinations (`max_ctr_complexity`, 4 when left unset, as without a constraint), with or without `rsm`, with
  `boosting_type='Plain'` or `'Ordered'` or with `use_pointwise_searcher` (the ranking losses: `'Plain'` and the default
  searcher; `'MultiRMSE'`: the default searcher). As CatBoost does for such a fit, the model so far is multiplied by `1 - 0.01 * learning_rate` before every
  tree after the first. With `grow_policy` left unset a constrained fit grows `'Depthwise'` trees as before.
- **`model_size_reg`** in `GradientBoosting`, CatBoost's parameter: a split on a category statistic that neither the
  model nor the tree being grown has used yet is scored down by
  `(1 + its distinct values / the most at that level) ** -model_size_reg`, the distinct values those of its feature or
  of its feature combination. Left unset nothing changes (CatBoost's own default is 0.5). Read by `'SymmetricTree'` fits
  of CatBoost's losses of one output with `boosting_type='Plain'` or `'Ordered'` or with `use_pointwise_searcher`, with
  or without feature combinations (`max_ctr_complexity`), `rsm`, `feature_fraction` and `monotone_constraints`; the
  ranking losses take it with `boosting_type='Plain'` and the default searcher. Read by `'Depthwise'` and `'Lossguide'`
  fits too, but for the ranking losses, `rsm`, `feature_fraction`, the split constraints and `bootstrap_type='Poisson'`.
- **`simple_ctr`, `per_feature_ctr` and `combinations_ctr`** in `GradientBoosting`, CatBoost's descriptions of the
  statistics made of a categorical feature, of one named by its column (`'0:Counter:Prior=0.5/1'`) and of a feature
  combination, a list of its texts such as
  `'Borders:TargetBorderCount=2:Prior=0.5/1'`: the types `'Borders'`, `'Buckets'`, `'BinarizedTargetMeanValue'`,
  `'Counter'` and `'FeatureFreq'`, their column and target border counts, the seven target border types and the priors.
  Every description of a fit that reads the target gives the same target borders. Left unset the fit is what it was.
- **`boosting_type='Ordered'` with `loss_function='MultiRMSE'`** in `GradientBoosting`: each tree's structure is searched
  over the folds of every target dimension together. With `boosting_type` left unset a MultiRMSE fit stays `'Plain'`.
- **`boosting_type='Ordered'` with `loss_function='QueryRMSE'`, `'PairLogit'`, `'QuerySoftMax'` and `'YetiRank'`** in
  `GradientBoosting`: the fit's permutations move whole query groups and its folds end at group ends, so a fold reads
  its own groups alone. Numeric, one-hot and categorical features (each category statistic reads the groups before its
  own in the fold's permutation; no feature combinations). With `boosting_type` left unset a ranking fit resolves to
  `'Ordered'` only for `'QueryRMSE'`; `'PairLogit'` and `'YetiRank'` below 50000 rows at 500 iterations or more were
  refused and now run `'Plain'`. The fitted model answers what it used as `boosting_type_`.
- **`pairs` without `group_id`** for `loss_function='PairLogit'` in `GradientBoosting`.
- **`cat_features` with `loss_function='MultiRMSE'`** in `GradientBoosting`; the category statistics read the last target,
  as CatBoost's do.
- **`feature_fraction` below 1** in `GradientBoosting` with categorical and one-hot features, with feature combinations
  and under Ordered boosting. A categorical feature is one feature of the draw.
- **`scoring=make_scorer(...)`** in `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`: early stopping
  by a metric of the library with its sign and keywords, beside a scorer's name.
- **`TreeExplainer` and `ImportedTreeModel.predict(pred_contribs=True)`** explain trees whose paths split on up to 1023
  different features (255 before).
- **`max_depth` and `max_leaf_nodes` of any size** in `GradientBoostingClassifier`, `GradientBoostingRegressor`,
  `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` (at most 16 and 65536 before). None is no limit
  in the HistGradientBoosting pair, whose splits must have a gain above 0, as scikit-learn's.
- **`GradientBoosting(loss_function='MultiRMSE')` starts each target at its mean**, CatBoost's default, unless
  `boost_from_average=False`; it started at zero. It takes `one_hot_features` and `eval_set`.
- **`GradientBoosting(interaction_constraints=[['a', 'b'], ['c']])`**: the groups of features that may interact by
  column name, as XGBoost takes them, read against the column names of the table the fit is given; and groups of
  different sizes given as lists, by name or by index (`interaction_cst` of the HistGradientBoosting pair takes the
  lists by index).
- **`categorical_features` of the HistGradientBoosting pair**, which was refused: column indices, a boolean mask,
  column names, or `'from_dtype'` (the default): the columns a data frame gives as categoricals. A split on a
  categorical feature sends a set of its categories to one child, by scikit-learn's rule (the categories of enough
  support sorted by their gradient statistic, scanned from both ends); a missing value is a category of its own and
  an unseen category at predict is read as missing. On every device, with more than two classes, with
  `max_features` below 1 and with `warm_start=True` (a warm fit keeps the first fit's categories), and as a step of a
  Pipeline or behind a ColumnTransformer. A feature holds up to 255 categories, scikit-learn's bound, and
  missing values beside them. Under `'from_dtype'` a table's categorical columns are categorical whatever their
  categories are (an Arrow dictionary of numbers included). `is_categorical_` is the fit's mask.
- **A one-hot category the fit did not see** (`one_hot_features`, and `cat_features` of few categories, of
  `GradientBoosting`) equals no fitted category at predict: it takes the not-equal side of every split on the column.
  It was read as the column's last fitted category. The model text of such a fit holds one border more for the
  column; predictions of fitted categories are unchanged.
- **`monotonic_cst` of the HistGradientBoosting pair**, every form of which was refused: the regressor takes it with
  each of its losses and the classifier with two classes, grown by scikit-learn's rule (a side's value is held to the
  node's bounds, a split in the wrong order is not considered, the two sides are bounded by the mid-point of their
  values, `min_samples_leaf` counts rows). `interaction_cst` of the regressor is taken with every loss too.
- **A multiclass boosting classifier's raw scores are scikit-learn's own**: `GradientBoostingClassifier` and
  `HistGradientBoostingClassifier` over three classes or more grow one tree per class at every stage and hold one
  score per class, each starting at the log of its class's share less the mean of those logs. `decision_function`,
  `staged_decision_function`, `init_`, `estimators_` and `apply` answer those scores and trees, where the last
  class's score was fixed at zero and a `GradientBoostingClassifier` with default node parameters grew one tree
  shared by the classes. A model of such a classifier saved by an earlier version is refused with a message that says
  to fit it again.
- **`subsample` below 1 in `GradientBoostingClassifier` and `GradientBoostingRegressor`** estimates each tree's leaf
  values from the rows the tree drew, as scikit-learn does; they were estimated from every row. `train_score_` is each
  stage's loss over the rows it drew, as scikit-learn's; it was over every training row.
- **`scoring` of `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`** takes the name of a scorer
  (`'accuracy'`, `'roc_auc'`, `'neg_mean_absolute_error'`, ...) or `None`: early stopping then reads that score of the
  validation rows, or of the training rows with `validation_fraction=None`. `train_score_` and `validation_score_`
  begin with the starting point's score, as scikit-learn's, and hold `n_iter_ + 1` values. It is taken beside
  `monotonic_cst` and `interaction_cst`, and what the scorer's metric warns of (an undefined precision) is a warning of
  the fit. `RFE` over a ranking `GradientBoosting` hands the held-out query ids of `eval_set` on.
- **`eval_metric='PFound'` of `GradientBoosting`**, CatBoost's metric, also as `'PFound:top=<positions>;decay=<probability>'`:
  the held-out queries of a ranking loss are judged by it, and `test_loss_curve_`, the overfitting detector and
  `use_best_model` read 1 - PFound. `eval_set=(X, y, group_id, subgroup_id)` names each held-out row's subgroup. Rows
  of equal score are read lowest relevance first, as CatBoost reads them.
- `score` of `HistGradientBoostingRegressor(loss='poisson')` is R^2 of `predict`, the exponential of the raw score.
- A `max_depth` above 16 and a `max_leaf_nodes` above 65536 are refused in the scikit-learn classes' own words;
  `score_function='SolarL2'`, `'LOOL2'` and `'SatL2'` and `subgroup_id` in one sentence each.

### Optimizers, schedules, graph layers and imported programs that keep what they are given

- **`cached=True` of `GCNConv` and `SAGEConv` keeps the first forward's graph** for every later forward, whatever edge
  arrays it is given, as PyTorch Geometric's `GCNConv`; an `x` of another node count is refused. Without it a forward
  always uses the values of the edges it is given.
- **`add_self_loops` of `GCNConv`, `neuralops.gcn_conv` and `Sequential.gcn_conv` is None by default**, as PyTorch
  Geometric's: self loops are added with `normalize` and not without; True with `normalize=False` is refused. A node
  whose edge weights sum to a negative number answers NaN there, as in PyTorch Geometric.
- **`CrostonSBA`** forecasts a series without a positive value by 0.95 times its last one, as statsforecast does.
- **`import_model(source, session=session)`** makes the program in your inference session, so an optimizer of that
  session trains it with `fit`, `fit_if`, `partition`, `distribute` and `save_training`.
- **`SequentialLR` and `ChainedScheduler`** keep each held schedule's step count, last rate and cycled momentum, as
  PyTorch's, in `state_dict()` and through a save.
- **`SGD.exp_avg` set before the first step** is the momentum buffer that step uses.
- **An optimizer's `load_state_dict`** takes `betas` and `eps` pairs given as one array of two; another size is refused.
- **`Embedding` takes `max_norm`, `norm_type`, `scale_grad_by_freq` and `sparse`**, as `torch.nn.Embedding`, also in
  `Embedding.from_pretrained` and `Session.embedding`. With `max_norm`, `forward` first rescales, in the layer's weight,
  the rows its ids name. A table read with `sparse=True` is stepped by SGD and Adagrad without `weight_decay` and refused
  by every other optimizer, in a program's `fit`, `distribute` and `partition` too, as in PyTorch.
- **A backward after its index was written in place is refused**, in PyTorch's words, for `embedding`, `index_select`,
  `gather`, the scatters, the segment reductions, tensor indexing and the graph layers. `Session.upload` and
  `load_weights` count as such a write, and every view of the tensor reads the new values.
- **`MoEBlock` and `Sequential.moe` take more activations** in `hidden_act`: `'gelu'`, `'gelu_pytorch_tanh'`, `'relu'`,
  `'relu6'`, `'leaky_relu'`, `'sigmoid'`, `'tanh'`, `'mish'`, `'linear'`, `'quick_gelu'`, `'gelu_10'`, `'laplace'` and
  `'relu2'` beside `'silu'`.
- **An upsample by one number before the input is known** takes a (channels, depth, height, width) input too, as
  `torch.nn.Upsample`.

### Neighbors, clusters and manifolds

- **`HDBSCAN` takes scikit-learn's metrics, `'precomputed'` and `metric_params`**, with `medoids_` in the metric.
  `approximate_predict` and `membership_vector` follow the `hdbscan` package's neighborhood for every `min_samples`.
- **`TSNE`, `trustworthiness`, `MDS`, `ClassicalMDS`, `Isomap` and `OPTICS` take every metric name of scikit-learn's
  `pairwise_distances`**, with `metric_params` where scikit-learn has it, and `'precomputed'`. `Isomap` and
  `trustworthiness` read a NaN as a missing value under `'nan_euclidean'`. `MDS` and `ClassicalMDS` refuse a precomputed
  matrix that is not symmetric, as scikit-learn does. The names each takes are scikit-learn's: `'infinity'` is refused.
- **The ball tree of `OPTICS` and `Isomap` searches `'seuclidean'`, `'mahalanobis'` and a weighted `'minkowski'`**, with
  their `metric_params`; the k-d tree refuses them, as scikit-learn's.
- **`UMAP(densmap=True)`** with `dens_lambda`, `dens_frac`, `dens_var_shift` and `output_dens`, as umap-learn's.
  `n_epochs=None` runs 500 epochs for at most 10,000 rows and 200 above, as there.
- **`PhenoGraph` takes `directed=True` and `jaccard=False`**, and `Leiden` a directed graph.
- **`Isomap(radius=...)` takes `neighbors_algorithm='kd_tree'` and `'ball_tree'`.**
- **`manifold.diffusion_pseudotime` and `DiffusionMap.pseudotime` detect branchings** (`n_branchings`, with
  `min_group_size` and `allow_kendall_tau_shift`), as Scanpy's `tl.dpt`: they then return the pseudotimes, each cell's
  group, its place in the order and the cells in that order. In C and the languages over it the method answers a
  result with these fields, where it wrote the pseudotimes into the caller's buffer.
- **k-means++ draws its first center by `sample_weight`**, as scikit-learn, in `KMeans`, `MiniBatchKMeans`,
  `BisectingKMeans` and `kmeans_plusplus`.
- **`KMeans.transform` and `KMeans.fit_transform` answer the Euclidean distance to each center**, as scikit-learn and as
  `MiniBatchKMeans` and `BisectingKMeans` do; they answered its square. `inertia_` and `score` still sum squares.
- **A row exactly at the radius is a neighbor under every `algorithm`** and on every device: the squared distance is
  compared with the squared radius, in the radius neighbors, `DBSCAN`, `OPTICS`, `MeanShift`, `spatial_neighbors`,
  `co_occurrence`, `ripley` and `spatial.KDTree`.
- **`spatial.KDTree`'s answers have one order on every device** where SciPy leaves it to its tree: equal distances by the
  lower row, pairs in ascending order.
- **`AgglomerativeClustering` and `FeatureAgglomeration` take fourteen more metrics** of `spatial.distance.pdist` without a
  connectivity graph, among them `'chebyshev'`, `'correlation'`, `'canberra'`, `'hamming'` and `'jaccard'`.
- **A clustering model saves whatever its options**: `GaussianMixture` of every `covariance_type`, `AgglomerativeClustering`
  of every linkage and metric, `DBSCAN`, `SpectralClustering` and `HDBSCAN` without prediction data.
- `ripley` takes Squidpy's metrics. A precomputed affinity that is not symmetric is averaged with its transpose, with a
  warning, by `SpectralClustering` and `SpectralEmbedding`, as in scikit-learn.

### Names, defaults and answers as the reference libraries have them

- **Python lists are read as their values** by every function that takes its arrays one by one: `stats.f_oneway([1, 2, 3], [4, 5, 6])`,
  `kruskal`, `levene`, `tukey_hsd`, `obrientransform`, `contingency.crosstab`, `linalg.block_diag` and the like used the lists' row
  numbers. `train_test_split`, `resample` and `shuffle` still hand a list's own objects back.
- **`linalg.block_diag` and the special functions of several results** (`special.airy`, `fresnel`, `ellipj`, `sici`, ...) answer
  in Python, where they answered `None`, and `out=` takes the tuple of their results.
- `interpolate.make_splprep(x)` and `metrics.consensus_score(a, b)` take each argument as one list or tuple, as SciPy and
  scikit-learn do, in a call and in a session; `interpolate.NdBSpline` is called and `interpolate.NdPPoly` is made again in Python.
- `get_support(indices=True)` of `RFE`, `RFECV`, `SelectFromModel` and `SequentialFeatureSelector` answers the positions as an array.
- **`score(X, y, sample_weight=)` of the naive Bayes, discriminant analysis and Gaussian process classes**,
  `ARDRegression.predict(return_std=True)`, `make_union(verbose_feature_names_out=)`, `cross_val_score` without `y`, and
  `check_input` of the trees' predictions and of `IncrementalPCA.partial_fit`.
- **`RandomTreesEmbedding.fit` and `fit_transform` take `sample_weight`**, and a forest, a tree or an embedding fitted inside
  a `Session` reads its sample weights where they lie on the GPU.
- **`linear_model.enet_path` and `lasso_path` take a `y` of several targets**, the paths of `MultiTaskElasticNet` and
  `MultiTaskLasso`; the four multi-task classes have `path`, as in scikit-learn.
- **`sparsify()` and `densify()`** of `LogisticRegression`, `LogisticRegressionCV`, `LinearSVC`, `SGDClassifier`,
  `SGDRegressor`, `SGDOneClassSVM`, `Perceptron` and the two passive-aggressive classes make `coef_` a sparse CSR matrix and
  a dense array again (C++, Go, Rust and Mojo read the matrix with `coef_csr`); `sparse_coef_` of
  `ElasticNet`, `Lasso`, `MultiTaskElasticNet` and `MultiTaskLasso` is their `coef_` as one.
- **`StackingClassifier.decision_function`, `SelectFromModel.partial_fit`, `HDBSCAN.dbscan_clustering(cut_distance)`** (of a
  clusterer fitted with `gen_min_span_tree=True`), and `correct_covariance` and `reweight_covariance` of `MinCovDet` and
  `EllipticEnvelope`.
- **`LinearRegression` has `rank_` and `singular_`** after every fit but one with `positive=True`, as in scikit-learn. They are
  computed when they are first read, from the factorization the fit solved by; `tol` is the cut of `rank_`.
- **A NaN in an `X` that lies on the GPU is a missing value to a forest's, a tree's and an embedding's fit**, as it is in an
  array; it was refused there.
- **Fitted attributes that hold another estimator:** `estimator_` of the forests, `IsolationForest` and `RANSACRegressor`,
  `indicator_` of the imputers, `le_` of `VotingClassifier`, `named_estimators` of the voting and stacking classes, `nbrs_` and
  `kernel_pca_` of `Isomap`, `tree_` of `KernelDensity`, `random_state_` of `LatentDirichletAllocation`, `base_estimator_` of a
  two-class `GaussianProcessClassifier`; and `estimators_samples_` of the forests and `max_features_` of `SelectFromModel`.
- **`get_lr()` of the learning-rate schedules** answers PyTorch's rule at the present epoch; `get_last_lr()` is the rate in use.
- **`reset_parameters()`** of `nn.Conv1d`, `Conv2d`, `BatchNorm1d`, `BatchNorm2d`, `LayerNorm` and `Embedding`, and
  `reset_running_stats()` of the batch norms: PyTorch's distributions, drawn from Mojolearn's seeded sequence.
- **The optimizers' hooks (`register_step_pre_hook` and the others) and `profile_hook_step` are refused in words**: no function
  of the caller runs inside an operation.
- The covariance estimators' `score(X_test)` and `error_norm(comp_cov)`, `KernelCenterer`'s `K` and `BernoulliRBM.gibbs(v)`
  have scikit-learn's argument names.
- The tensor of every `Session` operation and `nn.functional` function is `input`, PyTorch's name; it was `x` in 96 of them.
  So is the input of `training.linear_forward`, `rms_norm_forward`, `layer_norm_forward` and their backward functions.
- **An argument of the reference that has one value here is in the signature**, at the reference's default, and another
  value is refused in words: `foreach`, `fused`, `capturable` and `differentiable` of the optimizers (`Adam(params,
  foreach=None)` raised), `device`, `dtype`, `return_indices` and `padding_mode` of the `nn` layers, `Softmax(dim=-1)`,
  `Flatten(1, -1)`, `Softplus(beta, threshold)`, and arguments of `UMAP`, `RandomSurvivalForest`, `ARIMA`, `VAR`,
  `DRLearner`, `CSP`, `SPoC`, `GaussianCopula`, `NonlinearConstraint` and three `interpolate` classes.
- **`OneHotEncoder` and `RandomTreesEmbedding` answer a sparse CSR matrix by default**, as in scikit-learn;
  `sparse_output=False` gives the dense array.
- **`manifold.spectral_embedding(adjacency)` takes the affinity matrix**, with `eigen_solver` and `eigen_tol`. It built a
  neighbour graph of its argument by default.
- **SciPy's tuples in Python**: `brentq`, `brenth`, `ridder`, `toms748`, `bisect` and `newton` with `full_output=True` answer
  the root and one object, `fsolve` and `leastsq` their `infodict` as a dict, `fmin_l_bfgs_b` `(x, f, d)`.
- Defaults that were not the references': `shgo` samples `'simplicial'`, `ARIMA`'s order is (0, 0, 0), and `nn.RMSNorm`
  adds float32's machine epsilon.
- `idctn`, `dstn` and `idstn` take `orthogonalize`, and `UMAP` its first eleven parameters, by position; `AalenJohansenFitter`
  has lifelines' order.
- `UnivariateSpline`, `InterpolatedUnivariateSpline`, `LSQUnivariateSpline`, `gaussian_kde`, `BarycentricInterpolator` and
  `CensoredData` ask only for what SciPy's do.

### Classical models: parameters that were refused

- **`criterion='absolute_error'`** of `DecisionTreeRegressor`, `ExtraTreeRegressor`, `RandomForestRegressor` and
  `ExtraTreesRegressor`: a leaf answers the weighted median of its targets and a node's impurity is its mean absolute
  deviation, as scikit-learn's. It takes `sample_weight`, several targets, `max_leaf_nodes`, `min_impurity_decrease`,
  `ccp_alpha` and `monotonic_cst`, any `n_bins` and the forests' `max_leaves`, on the CPU and on a GPU. As in
  scikit-learn it is slower than `'squared_error'`. A split's threshold is a bin's value, as for the other criteria
  of these classes.
- **`criterion='friedman_mse'`** of the same four fits `'squared_error'` and warns, as scikit-learn 1.9 does. The
  spellings `'mse'` and `'mae'` are refused in scikit-learn's words: write `'squared_error'` and `'absolute_error'`.
- **`LogisticRegression(solver='saga')` and `'liblinear'`** fit the l1 and elastic-net penalties; `'lbfgs'` refuses those
  penalties in scikit-learn's words. **`LogisticRegressionCV`** searches `l1_ratios` with the Cs and takes a scorer's name.
- **`LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis` take `covariance_estimator`**, a covariance estimator
  of this library.
- **The naive Bayes classes take `alpha=0` with `force_alpha=True`** and, but for `CategoricalNB`, one `alpha` a feature.
- **`sparse_output=True`** of `LabelBinarizer`, `MultiLabelBinarizer` and `SplineTransformer` answers a CSR matrix, which
  the binarizers' and `OneHotEncoder`'s `inverse_transform` take.
- **`PCA(svd_solver='arpack')` and `TruncatedSVD(algorithm='arpack')`** run the restarted Lanczos method, on dense and
  sparse X. The start vector of an unseeded fit is fixed.
- `RidgeClassifier.score`, `RidgeClassifierCV.score` and `LogisticRegressionCV.score` take `sample_weight`.
- `LogisticRegression` fits an l1 or elastic-net penalty of three classes or more.
- `MissingIndicator(sparse=True)` answers a CSR matrix. `TargetEncoder` takes folds that leave rows out,
  and a splitter or folds given to one inside a `Pipeline`, `FeatureUnion` or `ColumnTransformer` are used there.
  `mutual_info_classif` and `mutual_info_regression` take any `n_neighbors` below the number of rows, and `stratify` any
  float32 matrix. The cross-validated linear models split any number of rows.
- A `GridSearchCV` whose `param_grid` holds estimators saves and loads.
- A transform that keeps a sparse input's structure answers a COO matrix as CSR; its values stood in the wrong places.

### Pipelines, searches and ensembles

- **`BaggingClassifier` and `BaggingRegressor` take `warm_start=True`**: an ensemble grown from 5 to 10 members is the one
  fitted at once.
- **Weights in cross-validation.** The searches' `fit` takes `sample_weight`, and `cross_val_score`, `cross_validate`,
  `cross_val_predict`, `validation_curve`, `learning_curve` and `permutation_test_score` take `params`, also
  `params={'step__sample_weight': w}` of a `Pipeline`.
- **The searches' `fit` hands its other keywords to every candidate's fit**, `step__keyword` of a `Pipeline` included, as
  scikit-learn's: an array of one value a row is cut to each fold's training rows. Held-out rows, `group_id` and `pairs` of a
  gradient boosting go the same way, and so do the keywords of an estimator below a search that is itself searched.
- **A regressor's `score` and `silhouette_samples` sum with less rounding**: their last digits may change past 256 rows.
- **A composition uses each step's own `fit_transform`.** A `Pipeline`, `FeatureUnion` or `ColumnTransformer` over
  `TargetEncoder`, `IterativeImputer`, `NMF`, `DictionaryLearning`, `Isomap` or `LocallyLinearEmbedding` handed the next
  step the `transform` of the training rows, where scikit-learn hands it the answer of `fit_transform`.
- **A search inside an estimator's folds halves by its own rows**, and a grid's `estimator__` names over `Bagging`,
  `AdaBoost`, `RFE`, `SelectFromModel` and `IterativeImputer` reach the estimator.
- **Fitted estimators where a fit is given**: `SelectFromModel(prefit=True)` and `StackingClassifier` / `StackingRegressor`
  with `cv='prefit'` take them; `set_params` keeps them, and a clone of a `FrozenEstimator` keeps its fit.
- **A precomputed matrix in a search or a cross-validation** is cut to the rows and columns of each fold's training samples.
- `learning_curve(exploit_incremental_learning=True)`, and `inspection.partial_dependence` with `custom_values` and
  `feature_names`.
- **Every estimator with a `cv` takes its splitter inside a composition**: `OrthogonalMatchingPursuitCV`,
  `MultiTaskElasticNetCV`, `MultiTaskLassoCV` and `GraphicalLassoCV` as a step of a `Pipeline` or a search's estimator.
  A fold that leaves out a row or names one twice is read as given; row numbers below 0 count from the end and one out of
  range is refused, as NumPy's. A grid of several dicts keeps the estimator's own folds for a dict without a `cv`.
- **`RANSACRegressor`'s `estimator`, and `DRLearner`'s `model_final` and `featurizer`, may be a search**, or an estimator
  over one, and a multi-output `y` may be of any integer type, of bools or of `float16`.
- **`UMAP` with every `init`, `KernelPCA(fit_inverse_transform=True)`, `LinearDiscriminantAnalysis`,
  `QuadraticDiscriminantAnalysis`, the covariance estimators, `RFECV`, `SequentialFeatureSelector` and the searches** are
  fitted on a device step's output where it lies.
- **`make_scorer`** in a search takes `labels`, `sample_weight`, `scale_by_half`, `replace_undefined_by` of
  `cohen_kappa_score`, `zero_division=nan` of the precision, recall and F scores, and the metrics `ndcg_score` and
  `dcg_score`; `TunedThresholdClassifierCV(scoring=...)` takes one. A `pos_label` beside an `average` other than
  `'binary'` is ignored with scikit-learn's warning.
- **`partial_fit` goes on after a `set_params`** of a `MiniBatchKMeans`' `n_clusters`, a `StandardScaler`'s `with_mean`
  or `with_std`, an MLP's `solver` or `activation`, or a meta-estimator's `estimator`, as scikit-learn's does. A fitted
  meta-estimator given an estimator of another class keeps its fit until the next one.

### Metrics, order statistics and scorecards

- **`stats.mstats`: the statistics of masked arrays**, 74 functions with SciPy's names and argument order: means, moments and
  scores, t tests, correlations and lines, goodness-of-fit and rank tests, trims, the quantiles of Harrell and Davis and of
  Maritz and Jarrett, seasonal trends. A masked array is the values and a mask beside them, in every language; Python takes and
  returns a `numpy.ma.MaskedArray`. Both may stay on the device, and the functions made of values have gradients.
- **Multilabel targets**: accuracy, zero-one and Hamming loss, the multilabel confusion matrix, precision, recall, F and
  Jaccard, the area under the ROC curve and the average precision, with their averages, as metrics and as scorers.
- **`silhouette_score` and `silhouette_samples` take a `metric`**, `'precomputed'` included, `sample_size` and
  `random_state`.
- **`quantile`, `percentile`, `nanquantile` and `nanpercentile` take `weights`** with `method='inverted_cdf'`, and these,
  `median` and `nanmedian` take `out`, as NumPy's.
- `resample.resample` takes `stratify` and `sample_weight`.
- `stats.power` takes `ttest_ind`'s `trim` and the tests' `keepdims` in `kwargs`. `logistic_inference` takes
  `cov_type='HC2'` and `'HC3'` of a class-weighted fit of two classes.
- **Files**: volumes named `.bz2`, a `.bz2` AFNI BRIK and `.bz2` svmlight files, MINC files whose image has a record
  dimension, and data frames in `obsm` and `varm` of an `.h5ad` file.
- **More files are read**: volumes and AFNI BRIKs packed with zstd (`.zst`), BRIKs written by `compress` (`.Z`),
  MINC files in the 64-bit NetCDF formats, SPM's `.mat` saved by MATLAB as v7.3, DICOM files of
  1-bit, 64-bit and floating-point pixels, and `.h5ad` files with soft or external links, AnnData 0.7's categorical columns
  or h5py's `lzf` compression, which `write_h5ad(compression='lzf')` writes. HDF5 datasets with checksums (`fletcher32`) or
  unlimited dimensions written with the newer file format are read too. An external link is followed to a file beside the one
  that holds it or below its directory, and to no other.
- **`woe_binning` takes `user_splits`, `user_splits_fixed`, `class_weight`, `outlier_detector`, `outlier_params` and
  `split_digits`** with optbinning's meaning. `cat_cutoff`, `max_bin_size` and the value of a category that was not in the fit
  now follow optbinning too.

### Forecasting and kriging

- **Prediction intervals** (`level`) of `AutoARIMA`, the Theta models, `ETS` and the Croston models, and the fitted values
  of the last three.
- **`VAR` takes `exog` and chooses its order by `ic`.** `UnobservedComponents.fit` takes seven methods by name, and its
  `predict` takes `dynamic` and `information_set`. `ProphetForecaster` takes `growth='logistic'` and `'flat'`.
- **The krigings** take `enable_statistics`, `pseudo_inv`, `coordinates_type='geographic'` and masked grids, and
  `UniversalKriging` the drift terms `'point_log'` and `'external_Z'`.
- The great-circle distance of two points almost opposite each other is right to float32; it was up to 0.014 degrees off.

### Survival, mixed models and samplers

- **`CoxPHFitter`'s spline and piecewise baselines**; `CoxTimeVaryingFitter.fit` with `formula`, `initial_point` and
  `fit_options`; covariates of the second parameter (`ancillary`, `model_ancillary`) and `fit_intercept=False` in the
  accelerated failure time models, whose `penalizer` now reaches that parameter, as in lifelines.
- **`GEE`** takes `weights`, `constraint`, `dep_data` and `scale`, and **`MixedLM`** `exog_vc`, `start_params`, `free`, `fe_pen`
  and `cov_pen`, as statsmodels.
- **`MixedLM.fit` runs `method='bfgs'`, `'lbfgs'` or `'cg'`** on the likelihood's gradient; without a word it tries them in
  that order, as statsmodels, where it ran Nelder-Mead (`'nm'`). Its `params`, `bse`, `tvalues`, `pvalues`, `cov_params` and
  `conf_int` hold the variance parameters after the fixed effects; `fe_params` and `bse_fe` are the fixed effects'.
- **`GEE.fit(cov_type='bias_reduced')`** gives Mancl and DeRouen's covariance, and **`Nested`** projects a correlation that
  is not positive definite by `cov_nearest_method='clipped'` (the default) or `'nearest'`; it halved it before.
- **`GARCH`** takes `mean` `'LS'`, `'AR'`, `'ARX'`, `'HAR'` and `'HARX'` with `lags`, `x` and `hold_back`, `dist` `'skewt'` and
  `'ged'`, any positive `power`, `rescale=True` with `scale_`, and `forecast(method='bootstrap')`.
- **`ARIMA` takes the trends `'t'`, `'ct'` and `'ctt'` and a polynomial list** such as `[1, 1, 0, 1]`, as statsmodels: powers
  of time as regressors of a model with ARIMA errors, a drift where `d` is 1, continued in every forecast; their
  coefficients come first in `beta_`. A power below `d + D` is refused, and so is `'c'` in a differenced model, where it was
  the constant of the differenced series: write `'t'`. A model of a trend or of regressors alone
  (`order=(0, 1, 0), trend='t'`) is fitted, and so is a seasonal model with `p`, `q` and the constant 0 on the CPU.
- **`ARIMA` over several `devices` takes regressors**, `exog` of each series split with it. The `params_` of a model of two
  parameters, fitted with one series per device, are each series' own.
- **`AutoARIMA.search` takes `D=[0, 1]`** (the seasonal strength of each series longer than two seasons chooses, above 0.64, as statsforecast), **any
  list of `d`** (its values alone are tested, in their order) **and `truncate`**, the last observations the orders are
  compared on. `seasonal_test` other than `'seas'` is refused.
- **`UnobservedComponents.fit` has statsmodels' defaults**, `method='lbfgs'` and 50 iterations (they were `'nm'` and 500), and
  its keywords in its order; `transformed=False` reads `start_params` as unconstrained.
- **`CausalLM.generate`, `stream`, `generate_text` and `stream_text` start from the model's own generation settings**:
  `CausalLM.load` reads `generation_config.json`, or `config.json` without one, so its end ids stop a row, and
  `max_new_tokens` may be left out. `eos_token_id=[]` stops at no id and `top_k=0` cuts none; `None` is the model's own.
- **`HMC` and `NUTS` take `dense_mass=True`**, `ParticleFilter` takes `qmc=True`, and `bayes.mcse` the median and quantiles.

### Explanations

- **`KernelExplainer` and `PermutationExplainer` evaluate the linear models on the GPU** in a GPU installation. The answer
  for a row does not depend on how many rows are explained together.

### In a Session

- **A number beside a tensor keeps the tensor's shape** in Python, as in PyTorch: `2.0 * x` of an `x` of shape `(n,)` is `(n,)` (it was `(1, n)`), and
  beside a 0-dim tensor the answer is 0-dim, on either side of `+`, `-`, `*`, `/`, `//` and `**`. `<`, `<=`, `>` and `>=` compare element by element, and
  `if x < 2:` asks the value of a tensor of one element. `x @ 2.0` and `x % 2` are refused.
- **Functions that write in place are nodes**: `nn.init`'s, `clip_grad_norm_` and an `out=` array write the tensor given, and
  a view is written through to its tensor. A backward is refused only when it needs a value that was overwritten, in
  PyTorch's words.
- **A function that answers text or an object is a node too**, and so is a run of an imported or saved program. A method of
  an estimator made outside the session runs on that estimator: `fit` fits the caller's own object.
- **`Program.save` writes the estimators a program calls into the file**, a Pipeline or a search whole, and the saved
  program an optimizer or a curve fit is given, so the file runs in another process and another language with the same
  bits. It is a snapshot: a later `fit` of the original does not change it. A program that fits an estimator made outside
  the session can be saved too. Such a file loads only with the release that wrote it, and says so otherwise.
- **A captured `Program` is a call of another program** (`Session.function("Program.run", [program, x])`), and a `Program` or
  an imported one has a saved state (`mojolearn_state_save`), its parameters and the estimators it calls with it.
- **A layer with weights, a learning-rate schedule at its epoch, a random stream or a loaded language model given to a
  session's function goes in as it is.** Before, a new one was made from its settings.
- **What `datasets.make_*` and `train_test_split` answer stays on the GPU** for the next call.
- **Gradients** of tables of distances without holding a number for every pair and feature, of `upfirdn` in its taps, of the
  spectral estimates, and of the barycentric, Krogh, Floater-Hormann, radial and scattered interpolators in their values
  and places. The gradient of a distance is 0 at equal rows and whole at ties, as in PyTorch.

### Signals, interpolation and the sparse eigensolvers

- **Complex values** in `tf2zpk`, `tf2ss`, `normalize`, `convolve2d`, `correlate2d`, `PPoly`, `BSpline`, `CubicSpline`,
  `interp1d` and `interpn`; a width or duty for each sample in `sawtooth` and `square`.
- **`Xdawn` takes pyRiemann's covariance estimators by name.**
- **`sparse.linalg.eigsh` and `eigs` with `sigma` or `M`** take matrices above 46,340 rows, by the sparse factorization.
- **`linprog`**: one large problem uses every GPU thread, with the same bits as any other route, and a solve lost to
  rounding answers status 4. `root(method='lm')` and `leastsq` take `factor`. `minimize_scalar`, `root_scalar` and the
  one-number searches evaluate a program that holds data on the GPU.

### Answers that change in their digits

The same on every device. None of these needs a change of your code; a stored number compared bit for bit does.

- **Optimizers**: Adam, AdamW, Adamax and NAdam form their bias corrections by one rule everywhere, and `max_grad_norm` of a
  compiled fit clips by the norm of the parameters' norms, so a compiled fit and the same optimizer stepped by hand train
  the same weights, bit for bit. From the fourth step the weights differ from 0.9.1's in their last bits.
- **Scores**: a regressor's `score`, `LogisticRegressionCV.scores_` and `RidgeCV.best_score_` are formed in float64.
- **`kl_divergence`, `silhouette_score` and `consensus_score`** add up in float64, whatever the number of rows.
- **`GEE`, `MixedLM` and `MixedGLM`** add long groups up in blocks of rows, and **`MiniBatchKMeans`** its weights in runs of rows.
- **The tails and quantiles of the gamma, beta, normal and noncentral laws** in `special` and `stats`, far from the center.
- **`linprog`, `least_squares`, `curve_fit`, `leastsq`** and the portfolios of least conditional value at risk: another route
  to the same optimum, within the stated tolerances.
- **`ProphetForecaster(growth='flat')`** starts at the mean of the series.
- **`fit_transform` of a composition** over the transformers named above, and weighted or seeded k-means starts.

### Hugging Face's, statsmodels' and arch's names and meanings

- **`CausalLM.generate`, `stream`, `generate_text` and `stream_text` take `do_sample`** in place of `greedy`, `top_k` is
  50 by default and at most the vocabulary, every id that ties with the last one kept is kept, and a sampled call
  without a seed repeats the same ids. A special token's text in a text prompt is that token.
- **They take Hugging Face's other generation settings**: `repetition_penalty`, `no_repeat_ngram_size`, `min_length`,
  `min_new_tokens`, `bad_words_ids`, `forced_bos_token_id`, `forced_eos_token_id`, `top_h`, `min_p`, `typical_p`,
  `epsilon_cutoff` and `eta_cutoff`, from the call or the model's `generation_config.json`; `generate` and `generate_text`
  also `num_beams` (beam search, sampled with `do_sample=True`) with `length_penalty` and `early_stopping`, and `generate`
  `num_return_sequences`, with a search's `scores`, `sequences_scores`, `beam_indices`, `logits` and `attentions`.
- **`CausalLM.load` reads a config's rotary scaling**, `linear`, `llama3`, `dynamic`, `yarn` or `longrope`, and its partial
  rotary width.
- **`TransformerBlock.backward`** serves every option of the float32 block (the norms, the MLPs, the biases, `qk_norm`,
  `rope_dim`, `rope_scaling`, `attn_softcap`, `norm_eps`), with a gradient for each optional tensor the block has.
- **`Tokenizer` takes `split_special_tokens`** in place of `allow_special`, and `decode` and `decode_batch` take
  `skip_special_tokens`.
- **`BpeTokenizer.encode` takes tiktoken's `allowed_special` and `disallowed_special`** in place of `allow_endoftext`: a text
  that holds `<|endoftext|>` raises unless the token is allowed or the check is disabled.
- **`SAGEConv` takes `aggr='softmax'` and `aggr='lstm'`**, PyTorch Geometric's; the LSTM's weights are in `state_dict`
  under its names.
- **`TransformerBlock` and `Session.attention_block` take Hugging Face's `dynamic`, `yarn` and `longrope` rotary
  scalings** in `rope_scaling`, and read it as the Python dict it is (one that holds a text was refused).
- **`Session.embedding_bag` (`mojolearn.nn.functional.embedding_bag`)**, PyTorch's: sums, means and maxima of bags of
  embedding rows, by `offsets` or one bag a row, with `per_sample_weights`, `padding_idx`, `include_last_offset`,
  `max_norm`, `scale_grad_by_freq` and `sparse`.
- **`mojolearn.cross_entropy` takes class probabilities**: a floating target of the logits' shape, with `weight`,
  `label_smoothing`, every reduction and the gradient, as PyTorch.
- **`GEE` starts a binomial or Poisson fit from the responses**, so large counts converge; it serves `params_niter` and
  `first_dep_update`, `conf_int` takes `cov_type`, and `score_test` answers a dict.
- **`UnobservedComponents` fits every component of statsmodels' class**: `cycle` (with `damped_cycle` and
  `cycle_period_bounds`), `freq_seasonal`, `autoregressive`, `exog` (as coefficients or, with `mle_regression=False`, as
  states), a season without a level, and the models without an irregular part by name (`'random walk'`, `'random trend'`,
  `'fixed intercept'`, ...). `use_exact_diffuse=True` counts the diffuse steps in the likelihood. `predict` and `forecast` take
  `exog` and `signal_only`, and `param_names` names every parameter. `nobs_effective` counts missing observations.
- **`ETS` chooses its model**: a `'Z'` in `model`, or `damped=None`, fits every admissible model of that form to each series and
  keeps the smallest corrected AIC, as statsforecast; `model='MMN'` and `'MMM'` give the trend that multiplies, with
  `predict_interval` from 5000 simulated paths of the model (`n_paths`), their seed fixed. Series of one repeated value are
  fitted however short they are, from four values on. `season_length` has no upper limit.
- **`ARIMA` with `d + D = 2` runs on the CPU**, with the GPU's bits; it was refused there.
- **`ARIMA.predict` and `ARIMA.forecast` take `level`** and return the prediction interval with the predictions
  (`predict_interval`, `forecast_interval`), with a trend and `exog` too, as statsmodels' `conf_int`.
- **`ARIMA.fit` refuses a constant column of `exog` beside an intercept**, as statsmodels does: the two coefficients are not
  determined.
- **`ExponentialSmoothing(initialization_method='heuristic')` is refused**: cuML's start is `'cuml'`.
- **`GARCH(p, o, q, power)`** takes its arguments in arch's order, the rest by name, and `mean` in any case.
- **`VAR.fit(trend='ct')` and `(trend='ctt')` are served**, and `ic` compares the orders with an intercept, as statsmodels
  does.
- **A converged `GEE` keeps the working correlation of its last step**, and `MixedGLM` starts from the responses.
- **`Nested` names `cov_nearest_method`**; `ETS` takes `phi` fourth, the rest by name.

### Arguments by position, in the reference's order

- **`GCNConv(in_channels, out_channels, improved, cached, ...)` and `SAGEConv(..., project, bias)`** take their
  arguments in PyTorch Geometric's order.
- **`device` is given by name** in `VarianceThreshold`, `TargetEncoder`, `LinearDiscriminantAnalysis` and the PyTorch
  layers; by position it is refused.
- **An estimator's sparse answer comes as `data`, `indices`, `indptr`**, in R's and Julia's CSR attributes too, and
  `UMAP.graph_` is a sparse matrix.

### Linear models: parameters with scikit-learn's meaning

- **`LinearRegression` fits several targets**: a `y` of shape (n_samples, n_targets) gives `coef_` of shape
  (n_targets, n_features) and one `intercept_` a target, the least squares of the smallest norm.
- **Metrics take labels that are whole numbers in a float array**, and the clustering metrics take text labels.
- **A Gram matrix given as `precompute`** (`Gram` for `lars_path`) is used in place of the rows' own by `lasso_path`,
  `enet_path`, `lars_path`, `Lars`, `LassoLars`, `LassoLarsIC`, and by `LassoCV` and `ElasticNetCV` on every fold whose
  columns the intercept did not center. `LarsCV` and `LassoLarsCV` warn and go on as with `'auto'`. `Lars.fit`,
  `LassoLars.fit` and `lars_path` read `Xy`; `enet_path(check_input=False)` does not compare the matrix with X.
- **`LinearSVC` and `LinearSVR` penalize the intercept by default**: `intercept_scaling` is 1, as in scikit-learn. Pass
  `intercept_scaling=None` or `penalized_intercept=False` for an intercept without a penalty.
- **`RANSACRegressor(estimator=...)` can be saved and loaded**, and sets its estimator's `random_state` to its own.
- **Linear models take a sparse X where scikit-learn's do.** `LinearSVC`, `LinearSVR`, `LogisticRegression`,
  `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, the `SGD` estimators, the generalized linear models and the others
  listed in the guide's "Sparse input" fit and predict one; the `Lars` family, `BayesianRidge`, `ARDRegression`,
  `TheilSenRegressor` and `OrthogonalMatchingPursuit` predict one. The functions `lasso_path`, `enet_path`,
  `ridge_regression` and `svm.l1_min_c` take one too. X is made dense once, but for the three below.
- **`LogisticRegression`, `LinearSVC` and `LinearSVR` read a sparse X as it is**: the fit and the predictions read the stored
  entries alone, and no dense copy is made. The bits change for a sparse X of more than 256 rows; below that they equal the
  dense fit's. A search over them, and `cross_val_score`, `cross_validate`, `cross_val_predict`, `validation_curve`,
  `learning_curve` and `permutation_test_score`, take a sparse X, its folds' rows drawn sparse, and a `Pipeline` hands them
  a sparse block from `OneHotEncoder(sparse_output=True)`, `SplineTransformer(sparse_output=True)`,
  `MissingIndicator(sparse=True)`, `TfidfTransformer` or a text vectorizer.
- **A `Pipeline` that starts with `CountVectorizer`, `TfidfVectorizer` or `HashingVectorizer` is fitted on a list of texts**,
  as in scikit-learn, and predicts and scores one; so does a search over it and a `FeatureUnion` of vectorizers. The texts
  are read where they are: no fold copies one. `TfidfTransformer` is a step of a `Pipeline` too.
- **`transform` of a `Pipeline` that ends in an encoder with a sparse answer or in a text vectorizer** holds the stored
  entries alone; it made every row dense and searched it.

### scikit-learn's helper functions

- **`utils`**: `gen_batches`, `gen_even_slices`, `compute_class_weight`, `compute_sample_weight`, `safe_sqr` and
  `shuffle`; `utils.extmath`: `row_norms`, `squared_norm`, `density`, `make_nonnegative`, `svd_flip`, `weighted_mode`,
  `cartesian`, `safe_sparse_dot`, `softmax`, `fast_logdet` and `randomized_range_finder`; `utils.sparsefuncs`:
  `mean_variance_axis`, `incr_mean_variance_axis`, `min_max_axis`, `count_nonzero`, `inplace_column_scale`,
  `inplace_row_scale`, `inplace_swap_row`, `inplace_swap_column` and `csc_median_axis_0`;
  `utils.random.sample_without_replacement`. In Python an `inplace_*` function changes the SciPy matrix it is given and
  returns nothing, as scikit-learn's; in every other language it returns the changed matrix. The product of two sparse
  matrices by `safe_sparse_dot` is sparse unless `dense_output=True`. `gen_batches` and `gen_even_slices` return an array
  of (start, stop) rows.
- **`datasets.load_svmlight_file`, `load_svmlight_files` and `dump_svmlight_file`** read and write svmlight / libsvm files
  by path, gzip files included. `load_svmlight_files` returns the list `[X1, y1, X2, y2, ...]`.
- **`tree.export_text` and `tree.export_graphviz`** write a fitted tree's rules and its DOT text.
- **`clone(estimator)`** as a function, **`get_config` / `set_config`**, `metrics.DistanceMetric`,
  `compose.make_column_selector` (called with a data frame in Python, R, MATLAB and Julia, or with the columns' names and
  dtypes in every language), and the constants
  `neighbors.VALID_METRICS`, `neighbors.VALID_METRICS_SPARSE` and `feature_extraction.text.ENGLISH_STOP_WORDS`.

### Survival analysis

- **`AalenJohansenFitter.predict(times, interpolate=False)`**, as lifelines has it: the cumulative incidence at each
  time, so `inspection.permutation_importance` takes the fitter with a scorer. `cumulative_density_at_times` also takes
  its times as a vector.

### Pharmacometrics: NONMEM's dose records

- **The steady-state infusion record** (`SS=1` or `2`, `AMT=0`, `RATE>0`, `II=0`) is served by
  `pharmacometrics.simulate`, by every propagator, and by `NonlinearMixedEffects`, by every method: the subject is at
  the steady state of an infusion at that rate, which ends at the record. In a one-compartment model the
  concentration is `RATE / CL`. A linear system that nothing leaves has no such state and is refused in those words.
- **`RATE=-1` and `RATE=-2` in `NonlinearMixedEffects`**: the infusion's rate or its duration is a parameter of the
  model, `R1` or `D1`, named in `dose_parameters` beside `ALAG1` and `F1` and estimated like the model's own
  parameters (with a random effect, bounds or `FIX` where asked). With a modelled duration the rate is
  `F1 * AMT / D1`; with a modelled rate the duration is `F1 * AMT / R1`. `ADDL`, `II` and `SS` work with both.
  `from_nmtran` reads `R1 = ...` and `D1 = ...` in `$PK`.
- **Infusions and steady-state doses into compartment 1 while `ALAG1` or `F1` is estimated**: both are served,
  where only boluses without `SS` were. A record with `RATE=-1` or `-2` in a model that does not name `R1` or `D1` is
  refused with the record's number and the parameter to name.
- **A steady-state regimen whose infusions last many dosing intervals** is served for any number of overlapping
  infusions by the closed-form and the estimators' propagators, where more than 32 running at once were refused: the
  earlier infusions' part of the state is a geometric sum in closed form. The doses of an `ADDL` series are still
  held one by one, 32 running at once. Where a modelled `D1`, `R1` or `F1` makes them overlap beyond that at a point
  the search tries, `NonlinearMixedEffects` rejects the point as it rejects any point with no finite objective and
  the fit warns once, naming the subject; at the initial estimates the fit is refused with the subject and the cause.

### A saved state is the whole state

- **A pickle or saved state of a neural object holds its weights and its progress**, where it held the settings alone:
  `TransformerBlock` and the Mamba blocks with their weights; their states and decode sessions with the caches and the
  position, so a loaded session decodes the token the saved one would decode next; `CausalLM` with its weights and
  `CausalLMState` with its caches; every optimizer with its parameter groups, their rates, step counts and moments,
  and with the model it steps; `GradScaler`; `LanguageModelTrainer`, also one made by `for_inference`; a `BatchFeed`'s
  batches; a `Worker`'s own trainer and events and a `Coordinator`'s events. Two things are said in words: an optimizer
  saved while joined to a `Coordinator` warns when it is loaded that `join` must be called again, and a decode session
  whose block has loaded other weights since it opened cannot be saved.
- **So does a layer's, a stream's and a schedule's.** `Conv1d`, `Conv2d`, the batch norms, `LayerNorm`, `GCNConv`,
  `SAGEConv`, `MoEBlock` and `Embedding` keep their weights; `RandomStream`, `Generator`, `Sobol`, `Halton`,
  `LatinHypercube`, `PoissonDisk` and the laws over them go on with the draw the saved one would make next; a
  learning-rate schedule and its optimizer stay at their epoch; a `BatchSource` at its batch. An estimator given a
  `RandomStream` as its seed is saved with the stream, in a pickle, a saved state and a model file, so its next fit draws
  the seed the saved one's would.
- **A learning-rate schedule's settings follow a load, and an edited setting keeps its place.** `state_dict()` holds every
  setting of the schedule (`OneCycleLR`'s and the warmup schedules', `MultiStepLR`'s milestones, `CyclicLR`'s
  `step_ratio` among them), `load_state_dict` takes them all, `ReduceLROnPlateau`'s `min_lrs` too, and the parameters
  and attributes answer the loaded values. `scheduler.gamma = 0.25` changes the setting alone: the epoch and the
  optimizer's rates stay, where the schedule started again at epoch 0. `MultiStepLR`, `CosineAnnealingLR`,
  `CosineAnnealingWarmRestarts`, `ReduceLROnPlateau`, `LinearLR`, `PolynomialLR` and `CyclicLR` take such an edit too.
- **A `Sequential` saved before it is fitted keeps its layers** and its `configure`: a loaded one was empty.
- **`min_data_in_leaf` means what CatBoost's parameter reference says it means**: a leaf with FEWER than that many rows
  is not split. It was read as the largest leaf that is terminal, one row off, and `min_samples_split` of the
  scikit-learn classes was converted around that. Models fitted with a value above 1 change.
- **An object two estimators share is still one after a load**: a kernel given to two members of an ensemble is saved
  once, and a parameter set through one member is read through the other, also while a clone of the ensemble is alive (the
  clone's kernels are its own at any depth). Model files of meta-estimators saved by an earlier version must be saved
  again; the refusal names both versions.
- **What has a file of its own says so.** A `Program`, a session in use, an imported graph and a `SingleCellData` with
  elements refuse a pickle in words that name the method to use; a pickle of one loaded empty.
- **A damaged saved state is refused.** It carries a checksum, read once at the load. States saved by an earlier
  version are refused with a message to save them again.
- **A `CausalLM` made from a plan and given its weights owns its decode states**: a state of one such model was taken
  by another, and a stream of one kept every other from loading weights.
### Arguments SciPy serves that were refused

- **`sparse.linalg.eigsh`** takes `M`, `Minv` and `OPinv`, and **`eigs`** `Minv`, `OPinv` and `OPpart`: the generalized
  problem and its shifted forms, by the dense eigensolver. The operators are matrices, sparse or dense, not functions.
  `eigs` takes a complex `sigma`.
- **`sparse.linalg.lgmres`** takes `outer_v` and **`gcrotmk`** `CU` and `discard_C`: in Python the lists SciPy changes in
  place; in every other language the vectors as rows, with what is left as outputs of `return_vectors`.
- **`sparse.linalg.splu` and `spilu`** take `options`, SuperLU's names, among them `SymmetricMode` and `ILU_MILU`.
- **`linalg.lstsq`** takes `lapack_driver='gelsy'`.
- **`spatial.ConvexHull`, `Delaunay`, `Voronoi` and `HalfspaceIntersection`** take `incremental=True`: the answer's
  `add_points` (`add_halfspaces`) makes it that of all the points together, until `close()`.
- **`cluster.hierarchy.to_tree`** takes `rd=True`, the list of nodes.
- **`sparse.linalg.qmr`** takes the preconditioners `M1` and `M2`; `gmres` takes `callback_type`; `svds` with
  `solver='lobpcg'` answers what it has at `maxiter`, with a warning, where it raised an error.
- **`linalg.qr` and `linalg.qr_multiply`** take `pivoting=True`.
- **`spatial.KDTree` and `cKDTree`** take `boxsize`, the periodic box.
- **`special`**: every elementwise function takes `where`, and those with several results a tuple as `out`. Without
  `out`, an element that `where` leaves out is 0.
- **`ndimage`**: `output` writes the answer into an array of yours, in its dtype; the distance transforms take `distances`
  and `indices`.
- **`stats.contingency.crosstab`** takes `sparse=True`, and **`stats.binned_statistic_dd`** `binned_statistic_result`.

### SciPy's graphs, trees and hulls

- **`sparse.csgraph.shortest_path` runs the method it is given**: Dijkstra, Floyd-Warshall, Bellman-Ford or Johnson; the
  last three take negative weights, and `'auto'` takes Johnson's when a weight is negative. New functions
  `bellman_ford`, `floyd_warshall`, `johnson`, `breadth_first_order`, `depth_first_order`, `reverse_cuthill_mckee`,
  `maximum_flow` and `min_weight_full_bipartite_matching` (float64 weights, compared and added exactly);
  `connected_components` answers `connection='strong'`.
- **`cluster.hierarchy`**: `cut_tree`, `optimal_leaf_ordering`, `linkage(optimal_ordering=True)`, and every metric of
  `pdist` by name in `linkage`.
- **`cluster.vq`**: `whiten`, `vq`, `kmeans` and `kmeans2`.
- **`spatial`**: `ConvexHull`, `Delaunay` and `Voronoi` in two or more dimensions, with exact side tests and
  `furthest_site`, `procrustes`, `distance_matrix`, and the nineteen distances of two vectors by name in
  `spatial.distance`, `jensenshannon` also of arrays along an `axis`.

### A method word runs the algorithm it names

- **`algorithm='kd_tree'` and `'ball_tree'` build and search that tree** in `NearestNeighbors`,
  `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor` and
  `LocalOutlierFactor`, on the device the estimator runs on, and `leaf_size` is read. The neighbors are the
  brute-force search's. A tree is refused, by name, only for a metric it cannot search. The neighbour estimators'
  `execution_` says what answered the last search. `'auto'` is the brute-force search. A saved model keeps the tree
  word and its leaf size. `NearestNeighbors.radius_neighbors` and `RadiusNeighborsTransformer` answer `'canberra'`,
  `'braycurtis'` and `'minkowski'` with p below 1, which they refused: through the tree named, and under `'auto'`
  through the tree that serves the metric.
- **A Gaussian process kernel made by the library answers its own parameters**: `get_params` of
  `clone_with_theta(...)`, of a fitted model's `kernel_` and of a `CompoundKernel`'s `kernels` read the class's
  defaults. A `Sum`, `Product`, `Exponentiation` or `CompoundKernel` made so has its operands as kernels
  (`k1__length_scale`), can be cloned, and has a digest. A Gaussian process loaded from a file owns the kernel its
  `kernel` parameter names, so `kernel__...` parameters can be read and the kernel used; they were refused.
  The same holds for every loaded estimator and what it was made with, at every depth: a pipeline's steps, a search's
  estimator, a voting ensemble's members, a sampler, a state-space model, a splitter, an optimizer.
- **`set_params` of a Gaussian process kernel** (`kernel.set_params(length_scale=2)`, `k1__length_scale` of a sum),
  as scikit-learn's: every estimator given the kernel sees the new value, and a clone has a kernel of its own.
- **`load_state_dict` of a neural block** (`TransformerBlock`, the Mamba blocks) matches the weights by name, in
  whatever order the mapping holds them; an ungated `mlp` ('gelu', 'gelu_tanh') loads without a gate.
- **`set_params` from `algorithm='brute'` to a tree** on a fitted neighbour estimator builds the tree with the
  estimator's `leaf_size`; it used 30.
- **A tree's name no longer runs another search.** `algorithm='kd_tree'` and `'ball_tree'` also build and search
  that tree in `DBSCAN` and `cluster.dbscan` (the radius neighbors), `HDBSCAN` and `OPTICS` and
  `cluster.compute_optics_graph` (the core distances), `Isomap` and `LocallyLinearEmbedding`
  (`neighbors_algorithm`: the neighbors at fit and at transform) and `KernelDensity` (the tree's own density sum
  under `atol` / `rtol`); `leaf_size` is read where the estimator has it. The later steps of each fit are the
  ones `'auto'` and `'brute'` run. A tree is refused, by name, only for a metric it cannot search, and `'rbc'` in
  the radius estimators. `OPTICS`, `LocalOutlierFactor`, `Isomap` and
  `LocallyLinearEmbedding` used to accept any text at all for this parameter.
- **`PoissonRegressor`, `GammaRegressor` and `TweedieRegressor`: `solver='lbfgs'` runs L-BFGS**;
  `solver='newton-cholesky'`, the default, runs the Newton solver these estimators ran before under every word
  (scikit-learn's default word is `'lbfgs'`). A call that does not name the solver is unchanged; one that names
  `'lbfgs'` now gets L-BFGS, whose coefficients agree with Newton's to the solver's tolerance, not bit for bit.
- **`KernelPCA(eigen_solver=...)`** runs each solver it names: `'dense'`, `'arpack'` (Lanczos; it raises when it does
  not converge) and `'randomized'` (with `iterated_power` and `random_state`; with no seed the draw is fixed);
  `'auto'` chooses by scikit-learn's rule. Any other text is refused in scikit-learn's words (every text used to
  run the dense eigensolver).
- **`FactorAnalysis`: `svd_method='lapack'` is the default**, the exact decomposition this estimator has always
  run; `svd_method='randomized'`, scikit-learn's default word, runs the randomized decomposition with
  `iterated_power` and `random_state` (with no seed the draws are fixed). A call that does not name the method is
  unchanged; one that names `'randomized'` used to get the exact decomposition.
- **`FastICA` and `decomposition.fastica`: `whiten_solver='svd'` whitens by the singular value decomposition of the
  data**, and `'eigh'`, the default, by the eigenvalue problem these fits have always solved (scikit-learn's default
  word is `'svd'`). A call that does not name the solver is unchanged; one that names `'svd'` used to get the
  eigenvalue problem. Any other text is refused (every text used to be accepted). `'eigh'` warns, as scikit-learn
  does, when it raises an eigenvalue near 0 to its floor; `'svd'` refuses a kept component whose singular value is 0.
- **`Ridge` and `ridge_regression`: `solver` runs the solver it names.** `'svd'`, `'lsqr'` and `'sparse_cg'` are new
  and run their own algorithms; `'sag'` and `'saga'` are refused (`ridge_regression(solver='sag')` used to run the
  closed form). `solver_` says `'cholesky'` for every `'auto'` fit that ran it. The default `'auto'` is unchanged.
- **`LocallyLinearEmbedding(eigen_solver='arpack')`** runs a shift-invert Lanczos iteration with `tol` and `max_iter`.
- **Wavelet transforms: the extension modes `'smooth'`, `'antireflect'` and `'periodization'`** (and their short names)
  in `signal.dwt`, `idwt`, `wavedec`, `waverec` and `WaveletPacket`.
- **`linalg`: SciPy's LAPACK driver words are accepted** in `eigh`, `eigvalsh`, `svd`, `null_space`, the tridiagonal
  eigenvalue functions and `lstsq` where they name the same decomposition: every driver word gives the same
  decomposition by one method here. `lstsq(lapack_driver='gelsy')` runs its own, a column-pivoted QR factorization.
- **`linalg.eigh` and `eigvalsh` solve the generalized problem**: with a positive definite `b`, `type` names
  `a x = w b x` (1), `a b x = w x` (2) or `b a x = w x` (3), and the drivers `'gv'`, `'gvd'` and `'gvx'` are accepted.
- **Parameters that now do what SciPy documents**: `linalg.svd(compute_uv=False, hermitian=True)` reads `hermitian`;
  `sparse.linalg.svds` takes `ncv` with every solver (it is `'arpack'`'s) and `v0` with `'lobpcg'` (the start for one
  vector); `ndimage.distance_transform_bf` takes `sampling` with every metric (it is the Euclidean one's);
  `stats.kstest` takes any `N` (it is not used when `rvs` is a sample); and `stats.qmc.MultivariateNormalQMC` and
  `MultinomialQMC` refuse `rng` and `seed` given together with an `engine` too.
- **`optimize.least_squares` and `curve_fit` read the data on the GPU in a GPU installation**: the residuals and
  the exact Jacobian are computed one data point a thread, and the trust-region steps, `tr_solver='lsmr'` and the
  covariance are computed on the GPU from a small triangle of the parameters' size. Their results change in the last
  bits.
- **`least_squares`, `leastsq`, `curve_fit` and `root(method='lm')` take their steps on the library's device**: a
  start given as a tensor on a GPU is read where it lies, and the solution, cost, residuals, Jacobian, gradient,
  optimality, active mask, `popt`, `pcov`, `fvec` and `cov_x` stay there. Bounds given as tensors on a GPU are checked
  where they lie, and so are `curve_fit`'s errors `sigma` (one, or one a point). `leastsq`'s `cov_x` changes in its
  last bits.
- **`optimize.nnls`** runs every pass over `A` on the GPU in a GPU installation (a problem with more rows than
  columns is first reduced by one QR factorization); its results change in the last bits.
- **`Leiden` and `PhenoGraph`: `'ModularityVertexPartition'` takes no resolution**, as in leidenalg; a resolution
  other than 1 under that name raises ValueError (it used to run `'RBConfigurationVertexPartition'`'s quality).
- **A word nothing runs is refused by name**: `woe_binning`'s `mip_solver` takes optbinning's `'bop'` and `'cbc'` (any
  text used to be accepted; both name the one exact dynamic programme), and `signal.iirdesign` names the Bessel word
  it was given when it refuses it, as SciPy does.
- **Names that share one computation say so**: `Isomap`'s `path_method`, `KMeans`' `'elkan'`, and `'lars'` / `'cd'` in the dictionary-learning estimators.

### Defaults are deterministic

- **A call with no seed gives the same answer every time, on every device.** With no seed, `KernelDensity.sample`,
  `GaussianMixture.sample`, `BayesianGaussianMixture.sample`, `stats.bootstrap`, `stats.permutation_test`,
  `inspection.permutation_importance`, `model_selection.permutation_test_score`, the sets of
  `conformal.split_conformal_set` and `SplitConformalClassifier` with `include_last_label='randomized'`,
  `RandomStream()`, a scrambled `stats.qmc.Sobol` / `Halton` and the `nn.init` functions use the fixed seed 0, as every
  estimator fit already does. The parameters keep the names scikit-learn, SciPy, NumPy and PyTorch give them; pass a seed of your own for different draws. Successive draws from one
  `RandomStream`, and successive `nn.init` calls of one program, still differ. Only the splitters draw a new seed at
  each call: `train_test_split`, the `KFold`, `ShuffleSplit` and `Repeated*` families, `check_cv`, `learning_curve`,
  `ParameterSampler` and the conformal splitters.
- **Layers made on their own without a seed start with different weights.** `Conv1d`, `Conv2d`, `BasicBlock`,
  `GCNConv`, `SAGEConv`, `MoEBlock` and an `Embedding` without a table draw their weights, and `Dropout2d` its masks, in
  turn from one fixed sequence, as PyTorch's layers draw from its default generator: two layers of one shape differ,
  and every run and every device gives the same ones. `random_state` now defaults to None (it was 0, which gave every
  layer of one shape the same weights); pass a seed for chosen weights. Loading a saved layer takes no draw. One more
  unseeded layer moves the draws of those made after it, as in PyTorch; layers made at the same time on several threads
  take their draws in the order they happen to be made, so give those seeds. Layers inside a `Sequential` are
  initialised from the model's own seed, as before.
- **A `Session`'s random operations without a seed draw afresh at every call.** `dropout`, `randn_like`, `randperm`,
  `gamma_sample`, `poisson_sample`, `multihead_attention`, `positional_encoding` and `dmpnn` with no `seed` and no
  `counter` (`randperm`: `epoch`), and `scan` and `checkpoint` with no `counter`, take the session's next draw: three
  dropouts give three masks, and every run gives the same three. They repeated one draw before. With a `seed` or a
  `counter` given they draw what they drew. `Session.reset` keeps the session's place in its draws, and
  `Session.save_state` / `load_state` carry it, so a resumed loop meets the masks the interrupted one would have; a
  state file saved by an earlier version is refused by name.

### mojolearn.nn.init

- `mojolearn.nn.init` holds PyTorch's initialisation functions with PyTorch's names, argument order and defaults:
  `uniform_`, `normal_`, `trunc_normal_`, `constant_`, `ones_`, `zeros_`, `eye_`, `dirac_`, `xavier_uniform_`,
  `xavier_normal_`, `kaiming_uniform_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None)`,
  `kaiming_normal_`, `orthogonal_`, `sparse_` and `calculate_gain`. Each writes the array it is given in place (a
  float64 array is filled with the float32 values) and returns its values; the refusals are PyTorch's words. The
  values come from the `generator` given (a `Generator`, its next stream) and are the same on every device; with
  `generator=None` the calls of a program draw in turn from one default `Generator(0)`, which moves on at each call as
  PyTorch's does: two layers of one shape differ, and every run draws the same values. Calls made at the same
  time on several threads take their values in the order they happen to run: give each thread a `Generator` of its
  own. A model's parameter is set through its state dict: `sd = model.state_dict(); nn.init.kaiming_uniform_(sd['0.weight']); model.load_state_dict(sd)`.
- `Generator.kaiming_uniform`, `xavier_uniform`, `kaiming_normal` and `xavier_normal` are removed: use the
  `nn.init` functions. `Generator.kaiming_uniform(shape, fan_in, a=None)` meant a = sqrt(5) (bound 1 / sqrt(fan_in));
  `nn.init.kaiming_uniform_`'s default is PyTorch's a = 0 (bound sqrt(6 / fan_in)).
- The array an `nn.init` function fills is never read: an uninitialised float64 or column-major array (`np.empty`,
  an R matrix) is filled and written back as it is given. C++ offers these functions and `clip_grad_norm_`, taking
  the array as a writable `mojolearn::InOut` (a non-const vector, array, span, matrix or pointer with its extents).
- An array a function writes in place (`nn.init`'s tensor, `clip_grad_norm_`'s gradients, every `out=`) follows each
  language's own rules. Rust takes it as an `ArrayMut`, made only from a mutable borrow (`&mut [T]`, `&mut Vec<T>`,
  `&mut Matrix<T>`, `MatrixViewMut`, `NdArray::as_array_mut`): a shared slice there no longer compiles; an
  optimizer's parameters (`build`) and the gradients its `step`, `zero_grad` and `grads_to_host` write are
  `ArrayMut`s too, and `ArrayRef::inout` is removed. R, MATLAB and Lean, whose arrays are values, never change the
  array given: the function works on its own buffer and returns the values (`w <- nn.init$uniform_(w)`;
  `clip_grad_norm_` returns the clipped gradients as `grads` beside the norm), and they no longer take an `out=`
  array (the function returns its output). Python refuses a read-only array there before the call. In Rust,
  `call_function` by path takes each array as a `FunctionArray` (`Read` an `ArrayRef`, `Write` an `ArrayMut`) and
  refuses a `Read` one where the function writes. Mojo calls such a function with `function_call_in_place`, which
  borrows its arrays `mut` (the written values are read back from the same list); `function_call` keeps its
  read-only borrow and refuses such a function in words. An optimizer's parameters and gradients in Mojo are
  `WritableMatrix` (made from a mutable borrow: `writable_f32`, `writable_vector`). The C function
  `mojolearn_function_describe` marks such a function with `MOJOLEARN_FUNCTION_WRITES_IN_PLACE`.
- Such an array is written in ANY layout: a column-major array of any rank (a Julia, R or MATLAB conv weight,
  `np.asfortranarray`), a strided view (`x[::2]`, negative strides), the other byte order, and an optimizer's
  column-major or strided parameters and gradients. The library works on its own C-order copy and writes the result
  back into the given array, in its layout, once the call has succeeded; a refused call leaves the array as it was.
  It was left unwritten without a word (0.9.1). A broadcast view (`np.broadcast_to`, a stride of 0), a view whose
  elements overlap in memory, an element type the library would convert (float16, bool, R integers holding NA) and
  two such arrays of one call sharing memory where either is written back from a copy are refused in words. A
  column-major array above rank 2 given to a method as a dense column-major word (not described) is refused in
  words: it was read in the wrong element order.
- A writable host DLPack tensor (a PyTorch CPU tensor) is filled in place (C++ `InOut::dlpack(tensor)`, Rust
  `tensor.as_array_mut()`). A tensor its producer marked read-only (a JAX array), and one lent from a value a language
  never changes in place (`dlpack_lend` of an R vector, a Lean value, a Rust shared slice), is refused in every language.
- `mojolearn.nn.init`'s functions fill a contiguous float32 tensor on a CUDA or ROCm GPU where it lies, as PyTorch's do:
  a PyTorch, CuPy or MAX tensor in Python (which returns the tensor itself), its DLPack tensor in every other language
  (synchronize the producer's stream first). `out=` of the `mojolearn.special`, `mojolearn.fft` and
  `spatial.distance.cdist` / `pdist` functions and `clip_grad_norm_`'s gradients are written on the device the same way.
- An optimizer takes its parameters and gradients as CUDA or ROCm tensors: `Adam([p])`, `step([g])`, `zero_grad` and
  `add_param_group` read and write them on the GPU. One call's tensors are all on the device or all on the host.
  `GradScaler`'s `unscale_` and `step` take them for every optimizer: the gradients are unscaled in place on the GPU,
  and one word (whether a gradient was inf or NaN) is read back to decide the step, as PyTorch's does.
  `step_accumulated` and `step_all_reduce` combine device gradients on the GPU, over arrays and over a model, and
  `params_to_device`, `step_device`, `params_to_host`, `grads_to_device` and `grads_to_host` move device tensors without
  a host copy; `step_device` takes device gradients whether the parameters came from the host or the GPU. Every optimizer
  takes them in both modes, `Adam(amsgrad=True)` and `Adafactor` of a `fast` library included.
- An optimizer's parameter that becomes NaN holds the same NaN word on every GPU and CPU in `identical` mode.
- `step_all_reduce` of an optimizer over a model keeps the model's parameters on the GPU between steps.
- `GradScaler.unscale_` refuses a second call before `update()` without touching the gradients, and a scaler made with
  `enabled=False` leaves them as they are, on a GPU gradient as on a host one.
- A function given `out` returns that array in Python, as SciPy does (`special.expit(x, out=out)` returned None).

### Sequential(layer, layer, ...) in every language

- The layers of a `Sequential` can be given as the constructor's arguments in every language, as PyTorch's
  `nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))` and Python's form: Julia `Sequential(l1, l2; ...)`, R
  `sequential(l1, l2, ...)` (and `length(model)`, `model[[i]]`), C++ `Sequential({l1, l2}, params)` and
  `Sequential(l1, l2)`, Rust `Sequential::with_layers(&[&l1, &l2])`, Go `NewSequentialOf(params, l1, l2)`, MATLAB
  `mojolearn.Sequential(l1, l2, Name, Value)`, Lean `Sequential.ofLayers #[l1, l2]`, Mojo
  `Sequential(l1.core_words(), l2.core_words())`; C passes the array of states and its count as before. Each builds
  the same model as the list form, in the same one construction call; the layers are declarations copied at
  construction, so temporaries are fine. Giving the layers both ways (as the arguments and by name) is refused in
  every language in the same words: `TypeError: Sequential() got layers twice: as the arguments and by name; give
  them once`. Python's `len(model)` / `model[i]` (the model's layer records) are in every language in its protocol
  idiom: Julia `length(model)` / `model[i]`, R `length(model)` / `model[[i]]`, C++ `size()` / `at(i)`, Rust `len()` /
  `get(i)`, Go `Len()` / `At(i)`, MATLAB `len(m)` / `getitem(m, i)` (from 0, as every getitem), Lean `size` / `get i`,
  Mojo `m.__len__()` / `m[i]` (a `NestedItem`). The schema keys `python_star` and `python_sequence_of` are `varargs` and
  `sequence_of` (one fact every language reads).

### UMAP: the embedding's metric and a target's metric

- **`UMAP(output_metric=...)`** lays the embedding out, and transforms new rows, in any distance umap-learn has a gradient
  for: euclidean, manhattan, chebyshev, minkowski, seuclidean, wminkowski, mahalanobis, canberra, braycurtis, cosine,
  correlation, hellinger, softmax_hellinger, symmetric_kl, haversine, hyperboloid and the three gaussian energies.
  `output_metric_kwds` gives its `p`, `w`, `sigma`, `vinv` or `z`. A saved model keeps both.
- **`UMAP(target_metric=...)`** reads a continuous `y` in the manhattan, chebyshev, minkowski (`target_metric_kwds`),
  squared euclidean or cosine distance too, and takes 'ordinal' and 'count' for one number per row and 'string' for one
  text per row, compared by edit distance.
- **UMAP inside a `Pipeline`, a `FeatureUnion`, a `ColumnTransformer` or a search** fits with or without `y`, and with
  `target_metric` 'categorical' or 'string' reads the labels as `UMAP.fit(X, y)` does, the label -1 as an unlabeled row.
- **Every start of UMAP** (`init`) is laid into [0, 10] in each component before the layout, as umap-learn does; the
  spectral starts, and an array with two equal rows, take umap-learn's small noise first, drawn from `random_state` and so
  the same on every run.
- **`SpectralCoclustering(n_clusters=1)`** is refused in scikit-learn's words.
- **`UMAP.load`** reads a model fitted with `metric='minkowski'` and a `p` other than 2.

### Parameters scikit-learn code passes

- **Text labels of several outputs.** `KNeighborsClassifier`, `RadiusNeighborsClassifier`, `DecisionTreeClassifier`,
  `RandomForestClassifier`, `ExtraTreesClassifier` and a `MultiOutputClassifier` over them take a 2-D `y` of texts, one
  column per output: `classes_` holds one sorted array per output, `predict` answers the labels and `predict_proba` one
  array per output, also after a save and a load. As in scikit-learn, `y` is one array of one kind, so a column of
  numbers beside a column of texts is text in both. Every language takes them: a 2-D array, an object array, a list of
  rows or a DataFrame in Python, a character matrix or a data frame in R, `LabelMatrix` in Go, `PackedText::matrix` in
  Rust, `TextLabels::matrix` in C++, a matrix of strings in Julia, a cell matrix in MATLAB, `NDArray.ofStringRows` in
  Lean and `outputs=` of `fit` and `score` in Mojo. In C++ `predict_text` answers a `LabelMatrix`: the texts with
  `rows()`, `cols()` and `(i, j)`.
- **A 2-D `y` of texts in model selection.** `cross_val_predict`, `cross_val_score` and `cross_validate` take one for a
  classifier of several outputs, `StratifiedShuffleSplit.split` and `train_test_split(stratify=)` make each distinct row
  one class, as scikit-learn does (`stratify` takes several columns of numbers too), and `check_cv` answers a `KFold` for
  a `y` of several columns. `cross_val_predict` of text labels answers a text array.
- **`tree.ExtraTreeClassifier` and `tree.ExtraTreeRegressor`**: one extremely randomized tree, `DecisionTree*` with
  scikit-learn's defaults for them (`splitter='random'`, `max_features='sqrt'` / `1.0`), with every method and attribute
  of `DecisionTree*`, model files and ONNX export. With no `random_state` the draws are those of seed 0.
- `max_features_` is there for a tree with `splitter='random'` too, and such a tree predicts with the
  `inference_engine` it is given (it always used the default one).
- **`model_` of `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`** is the fitted model as text, as
  `GradientBoosting*` has it (scikit-learn keeps this pair's trees private), and `digest_` reads it: two fits with
  different trees no longer have one digest.
- **`NuSVC` and `NuSVR`** (`sklearn.svm`): `SVC` and `SVR` with `nu`, a bound on the fraction of errors, in the place
  of `C` (`NuSVC`) or `epsilon` (`NuSVR`), with their methods, attributes, model file and several-device fits.
  `NuSVC` refuses a `class_weight`, which scikit-learn accepts and ignores; `sample_weight` weights the rows.
- **`GraphicalLasso`, `GraphicalLassoCV` and `covariance.graphical_lasso`** (`sklearn.covariance`): a sparse inverse
  covariance under an l1 penalty, each column's Lasso by coordinate descent or, with `mode='lars'`, the least-angle
  path. `covariance='precomputed'` takes the covariance itself; `costs_` keeps the objective and the dual gap of every
  sweep. `GraphicalLassoCV` chooses `alpha` over a refined grid or a list, with `cv` an int, a splitter or index pairs;
  `cv_results_` is a dict with scikit-learn's keys. `score`, `mahalanobis`, `error_norm` and `get_precision` are those
  of the other covariance estimators.
- **`Birch`** (`sklearn.cluster`): `threshold`, `branching_factor`, `n_clusters` (an int, `None`, or any
  clusterer with a `fit_predict` of rows: `AgglomerativeClustering`, `KMeans`, `DBSCAN`) and `compute_labels`, with
  `fit`, `partial_fit` (without `X`: only the grouping again), `predict`, `transform`, `subcluster_centers_`,
  `subcluster_labels_` and `labels_`. The tree's sums are float64; it is built on the CPU, one row after another, and the
  grouping, labels and distances run on the chosen device.
- **`FeatureAgglomeration`** (`sklearn.cluster`): `AgglomerativeClustering`'s tree over the columns of `X`, with its
  parameters, `transform` and `inverse_transform`. `pooling_func` is a name (`'mean'`, `'median'`, `'max'`, `'min'`),
  not a function.
- **`feature_extraction.image`** (`sklearn.feature_extraction.image`): `extract_patches_2d`,
  `reconstruct_from_patches_2d`, `PatchExtractor`, `img_to_graph` and `grid_to_graph`, with scikit-learn's parameters.
  Patches and graphs are float32. With `max_patches` and no `random_state` the same patches are drawn on every run, and
  a graph is a CSR matrix (`return_as="array"` for a dense one). `grid_to_graph`'s matrix is a `connectivity` for
  `FeatureAgglomeration` and `AgglomerativeClustering`.
- `AgglomerativeClustering.fit` refuses a NaN or an infinity in `X` (it was let through), and warns, as scikit-learn
  does, when the connectivity matrix has several connected components.
- **`decomposition.MiniBatchNMF`**: `NMF` learned from mini-batches of rows, with scikit-learn's parameters
  (`batch_size`, `forget_factor`, `fresh_restarts`, `max_no_improvement`, `transform_max_iter`, every `beta_loss`,
  the penalties and every `init`), `partial_fit`, `transform` and `inverse_transform`. A saved model carries what
  `partial_fit` goes on from. The mini-batches are the rows in their order; a negative X is refused by `partial_fit`
  and `transform` too.
- **`beta_loss` of `NMF`, `MiniBatchNMF` and `non_negative_factorization` takes any finite number**, not only 0, 1 and
  2 (with `solver='mu'`, as in scikit-learn). A fit that reaches `max_iter` with `tol > 0` now warns in scikit-learn's
  words. `NMF` refuses a zero in X when `beta_loss` is 0 or below, and a starting `W` or `H` that is negative or all
  zeros; `NMF(init='custom').fit_transform(X, W=W, H=H)` returns the fit's own `W` in every language, and
  `non_negative_factorization` uses a number given for `alpha_H`.
- **`cross_decomposition.PLSSVD`**: the singular vectors of the cross-covariance of `X` and `y`, signed as scikit-learn
  signs them, with `transform` and `fit_transform` of `X` alone or of both.
- **`mojolearn.datasets`** draws sample data with scikit-learn's names, parameters and returns: `make_blobs`,
  `make_classification`, `make_regression`, `make_moons`, `make_circles`, `make_swiss_roll`, `make_s_curve`,
  `make_gaussian_quantiles`, `make_hastie_10_2`, `make_multilabel_classification`, `make_biclusters`,
  `make_checkerboard`, `make_friedman1`, `make_friedman2`, `make_friedman3`, `make_low_rank_matrix`,
  `make_sparse_coded_signal`, `make_sparse_uncorrelated`, `make_spd_matrix` and `make_sparse_spd_matrix`. X and real
  targets are float32. Without a `random_state` the data is the same every time; the numbers are Mojolearn's own, not
  NumPy's. On a GPU installation the data is drawn on the GPU, the same as on the CPU. `sparse_format='csr'`,
  `sparse=True` and `return_indicator='sparse'` answer a compressed matrix (another `sparse_format` is refused by name),
  and `make_classification(return_X_y=False)` answers a Bunch with `feature_info`. The bundled data sets
  (`load_iris` and the others) are not included.
- **`DummyClassifier` and `DummyRegressor`** (`sklearn.dummy`), the baselines: every strategy, `constant`, `quantile`,
  `sample_weight`, several outputs, `predict_log_proba`, `return_std` and `score(None, y)`. The draws of `'stratified'`
  and `'uniform'` are fixed without a `random_state`. `class_prior_` of a fit on several outputs is a list, one array an
  output. A GPU installation counts, sums, sorts and answers on the GPU.
- **`KNeighborsTransformer` and `RadiusNeighborsTransformer`** (`sklearn.neighbors`): the neighbor graph as a
  transformer, with `mode`, every metric of `NearestNeighbors` and `n_neighbors + 1` entries a row for
  `mode='distance'`. `transform` returns `indptr`, `indices` and `data`.
- **`BernoulliRBM`** (`sklearn.neural_network`): `fit`, `partial_fit`, `transform`, `gibbs` and `score_samples` by
  scikit-learn's update rule, on the GPU too. A saved model carries the chain `partial_fit` goes on from. Without a
  `random_state` a fit is the same every time. `gibbs` returns a boolean array and takes one.
- **`metrics.pairwise.PAIRWISE_DISTANCE_FUNCTIONS` and `PAIRWISE_KERNEL_FUNCTIONS`**, the tables behind scikit-learn's
  `distance_metrics()` and `kernel_metrics()`: metric name to function name.
- **`NeighborhoodComponentsAnalysis`** (`sklearn.neighbors`): every `init` (an array too), `warm_start`, `max_iter` and
  `tol`; the fit and `transform` run on the GPU. Without a `random_state` the draws of `init='random'` are fixed. A
  `callback` is refused: nothing calls back into Python.
- **`KDTree` and `BallTree`** (`sklearn.neighbors`): `query`, `query_radius`, `two_point_correlation` and
  `kernel_density` under each tree's own metrics. A tree is built and searched on the device the estimator runs on; its
  neighbors and distances are the brute-force search's, ties by the lower index. `query_radius` returns its rows
  compressed (`indptr`, `indices`, `distances`), as `NearestNeighbors.radius_neighbors` does, where scikit-learn
  returns one array per query. The metric's keywords are `p` and `metric_params`; a Python function as the metric is
  refused.
- **`SpectralCoclustering` and `SpectralBiclustering`** (`sklearn.cluster`): every parameter, `rows_`, `columns_`,
  `biclusters_`, both label arrays, `get_indices`, `get_shape` and `get_submatrix`. Without a `random_state` the fit is
  fixed. `svd_method='arpack'` and `'randomized'` use the same singular vectors: the leading one is left out.
- **`precompute` of `Lasso` and `ElasticNet` takes the Gram matrix itself**, an array of shape (n_features, n_features),
  read as scikit-learn reads it: with `fit_intercept=True` and columns whose mean is not 0 the fit warns and puts it
  aside; otherwise one element is checked against `X` (`ValueError` when it differs) and the matrix is used. A saved
  model keeps it, and inside another estimator every fit reads it over its own rows. `LassoCV` and `ElasticNetCV` take
  it too: each fold compares it with its own rows, as in scikit-learn, and is fitted on its own Gram matrix.
- **`early_stopping`** (with `validation_fraction`, `n_iter_no_change` and `tol`) of `SGDClassifier`, `SGDRegressor`,
  `Perceptron`, `PassiveAggressiveClassifier`, `PassiveAggressiveRegressor`, `MLPClassifier` and `MLPRegressor` sets
  ceil(validation_fraction * n) rows aside (each class keeps its share for the classifiers), trains on the others,
  scores the held-out rows after every epoch (accuracy or R^2) and stops by scikit-learn's rule, on the CPU and every
  GPU. The MLPs keep the best epoch's parameters and set `validation_scores_` and `best_validation_score_`
  (`best_loss_` is then None). The rows are drawn from `random_state` by Mojolearn's own random stream, the same on
  every device but not scikit-learn's rows. As in scikit-learn, `partial_fit` refuses it; an MLP fitted with it goes on
  with `partial_fit` once `early_stopping` is set to False.
- **`average`** of `SGDClassifier`, `SGDRegressor`, `PassiveAggressiveClassifier`, `PassiveAggressiveRegressor` and
  `SGDOneClassSVM`: True averages the weights of every update, an int k those from the k-th sample on; `coef_` and
  `intercept_` (`offset_`) are the averages once they start, and `partial_fit` continues both the averages and the last
  weights. With a minibatch each step counts for its rows; with an L1 penalty and `batch_size=0` each step's weights
  are averaged before the penalty truncates them.
- `GradientBoostingClassifier` and `HistGradientBoostingClassifier` stopping early set aside exactly
  ceil(validation_fraction * n) rows, each class by scikit-learn's proportional rule (each class's share was rounded on
  its own), and refuse a class of one row as scikit-learn does. `GradientBoostingClassifier` also refuses a split that
  leaves a class without a training row.
- An SGD model saved after `partial_fit` and loaded continues with the same row order and learning rate as the original.
- A fitted number that may be None (`best_loss_`, `best_validation_score_`, `n_nonzero_coefs_`, an optimizer's
  `total_norm_`) is `std::optional` in C++, a pointer in Go, `Option` in Rust and `Optional` in Mojo; None was an error.
  An attribute that is None is None in every language's reading (`history_` read as an empty table in some).
- **`selection='random'`** of `Lasso`, `ElasticNet`, `LassoCV`, `ElasticNetCV`, `MultiTaskLasso`,
  `MultiTaskElasticNet`, `MultiTaskLassoCV`, `MultiTaskElasticNetCV` and of `lasso_path` / `enet_path` updates, at
  every step, a coefficient drawn at random (scikit-learn's rule: each of the n_features steps of an epoch draws one
  feature uniformly, with replacement), seeded by `random_state`, on the CPU and every GPU, on every route of the fit
  (the row sweeps, the Gram sweeps, the weighted fit, every fold's path and the final fit of the CV forms, every alpha
  of a path). The random order comes from Mojolearn's own random stream: the same on every device and in every
  language for one seed, but not scikit-learn's order, so a random fit is not scikit-learn's fit bit for bit (both
  reach the same minimizer). `random_state` is now read by these estimators (None is the fixed seed 0) and, as in scikit-learn, must be None or
  an int in [0, 2**32 - 1]. A fit that
  leaves `selection='cyclic'` runs as before. On the CPU, `dual_gap_` of `Lasso` / `ElasticNet` now holds the fit's
  duality gap (it read 0.0).
- **`monotonic_cst`** of `DecisionTreeClassifier`, `DecisionTreeRegressor` (either `splitter`),
  `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier` and `ExtraTreesRegressor` enforces a monotonic increase (1) or decrease (-1) of the prediction along each feature
  (0: free), by scikit-learn's rule: a split whose children go against a constraint or leave the bounds of their
  constrained ancestors is not taken, the children inherit the bounds, and every leaf is clipped into its bounds; for
  a binary classifier the constraint holds over the probability of the positive class. On the CPU and every GPU. It is
  refused, in scikit-learn's words, for multiclass classification and for a fit on several outputs. `tree_.value` holds
  every node's value clipped into its bounds, and a split that `ccp_alpha` collapses predicts it. The
  children's values are compared in float32. `AdaBoost*` and `Bagging*` over such a tree keep its constraint. A fit
  that leaves `monotonic_cst` at None runs as before.
- **`ccp_alpha`** of `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`,
  `RandomForestRegressor`, `ExtraTreesClassifier` and `ExtraTreesRegressor` prunes each grown tree by minimal
  cost-complexity pruning, scikit-learn's weakest-link rule, on the CPU and every GPU; predictions, `apply`,
  `decision_path`, `tree_`, `get_n_leaves` and `feature_importances_` follow the pruned trees. A fit
  on several outputs is pruned by the mean of the outputs' impurities. For a regressor it is served with
  `criterion='squared_error'` and `'poisson'`; `oob_score=True` scores the pruned trees. parsnip's `decision_tree(cost_complexity)` is `ccp_alpha`. A fit that leaves `ccp_alpha` at 0.0
  runs as before.
- **`cost_complexity_pruning_path(X, y, sample_weight=None)`** of `DecisionTreeClassifier` and `DecisionTreeRegressor`
  returns the effective alpha of every pruning step (`ccp_alphas`) and the summed impurity of the leaves that remain
  (`impurities`), as scikit-learn's.
- **`Nystroem(kernel_params=...)`** gives the kernel's `gamma`, `degree` and `coef0` where the estimator's own
  parameter of that name is None, as scikit-learn does; other keys change nothing. `KernelRidge` and `KernelPCA`
  accept `kernel_params`, and `SpectralClustering` accepts `degree`, `coef0` and `kernel_params`: as in scikit-learn
  they change nothing for the named kernels and affinities offered.
- **`Lasso(precompute=...)` and `ElasticNet(precompute=...)`** take True, False or 'auto'. True runs scikit-learn's
  Gram-matrix coordinate descent, for any number of features, on the CPU and every GPU; False never forms the Gram
  matrix, as in scikit-learn; 'auto', the default here (scikit-learn's default is False), leaves the route to the fit's
  size rule as before. Every choice reaches the same minimizer to rounding.
- **`Lasso(positive=True)` and `ElasticNet(positive=True)`** force the coefficients to be positive, by scikit-learn's
  rule (a coordinate whose update would be negative is set to 0, and the duality gap of the stopping rule uses the
  largest signed correlation), on the CPU and every GPU, on every route of the coordinate descent. A fit that leaves
  `positive` at False runs as before.
- **`Lasso(warm_start=True)` and `ElasticNet(warm_start=True)`** reuse the solution of the previous call to fit as
  the starting point, as scikit-learn does: the fitted `coef_` starts the coordinate descent (its residual is set up
  once from it), on the CPU and every GPU, on every route (the per-coordinate row sweeps, the Gram-matrix sweeps, the
  weighted fit, the `fast` Gram and multi-device forms). As in scikit-learn, the duality gap of the start is checked
  before the first sweep, so a refit whose starting point already meets the tolerance runs no sweep (`n_iter_` 0).
  Before the first fit the start is zero; a refit on data with another number of features raises `ValueError`. A
  fit with `warm_start=False` runs as before.
- **`MultiTaskElasticNet(warm_start=True)` and `MultiTaskLasso(warm_start=True)`** start the multi-task coordinate
  descent from the fitted `coef_`, as scikit-learn does, on the CPU and every GPU; as there, a refit whose starting
  point already meets the tolerance runs no sweep (`n_iter_` 0). A refit on another number of features or targets
  raises `ValueError`.
- **`PoissonRegressor`, `GammaRegressor`, `TweedieRegressor` and `HuberRegressor` take `warm_start=True`**: a refit
  starts from the fitted `coef_` and `intercept_` (and, for `HuberRegressor`, `scale_`), as scikit-learn does, on
  the CPU and every GPU; before the first fit the start is the usual cold one. A refit on another number of features
  raises `ValueError`.
- **`Lars` and `LassoLars` take `jitter`** (with `random_state`): uniform noise in [0, jitter) added to `y` before the
  fit, as in scikit-learn, from Mojolearn's own random stream, the same on the CPU and every GPU.
- **`LogisticRegressionCV(refit=False)`** averages each fold's coefficients at that fold's best C, as scikit-learn
  does, and runs no final fit (`C_` is the average of those C values). `dual=True` is refused in
  scikit-learn's words: `solver='lbfgs'` has no dual formulation.
- **`LogisticRegressionCV(use_legacy_attributes=False)`** gives the fitted attributes scikit-learn 1.10's layout: `C_`
  and `l1_ratio_` floats, `scores_`, `n_iter_` and `coefs_paths_` arrays led by the folds. In both layouts `n_iter_`
  now holds the iterations of every fold's fit at every C, as scikit-learn's does (it was the final fit's count).
- **`RidgeCV` takes a 2-D `y`** (one row of `coef_` and one intercept per target; with a `cv` the mean R^2 over the
  targets chooses), and **`alpha_per_target=True`** chooses each target's own alpha by the efficient leave-one-out:
  `alpha_` and `best_score_` then have shape (n_targets,). It is refused together with a `cv`, as in scikit-learn.
  `RidgeCV` and `RidgeClassifierCV` take an alpha of 0 with a `cv`.
- **`RidgeCV(scoring=...)` and `RidgeClassifierCV(scoring=...)`** take scikit-learn's scorer names. With `cv=None` the
  scorer reads the leave-one-out predictions, which `cv_results_` then holds; with a `cv`, each split's held-out rows.
  A callable is refused: name the scorer. With two classes and `cv=None`, scikit-learn 1.9.1 scores `RidgeClassifierCV`
  against a constant class, so its first alpha is always chosen; Mojolearn scores the classes the leave-one-out
  predictions give (their sign). The scorers of a positive class (`f1`, `precision`, `recall`, `jaccard`,
  `average_precision`) read the label 1, inside a pipeline or another meta-estimator too. A fit on class codes takes the
  codes as its labels, so those scorers read the class 1. On a GPU every scorer reads the predictions on the device.
- Behaviour change, scikit-learn 1.9.1's shapes: `coef_` of one target is a vector of `n_features` in `Ridge`, `RidgeCV`,
  `RidgeClassifier` and `RidgeClassifierCV` (it was one row for a `y` of shape (n, 1) and for two classes), and
  `Ridge` and `RidgeCV` predict (n,) for that `y`. `RidgeCV` fitted on a `y` of shape (n, 1) gives `intercept_` of
  shape (1,) and `cv_results_` of shape (n, 1, n_alphas). With `fit_intercept=False` the `intercept_` of all four is the
  float 0.0 (it was one zero per target or class).
- **`gaussian_process.kernels.CompoundKernel`**, the `kernel_` of a `GaussianProcessClassifier` of more than two classes
  (it was the one kernel the classes shared), as in scikit-learn: `kernels`, `theta`, `bounds` and `n_dims`.
- **`gaussian_process.kernels.RationalQuadratic`, `ExpSineSquared`, `DotProduct`, `PairwiseKernel` and
  `Exponentiation`** (`kernel ** exponent`), and `Matern` at every `nu` up to 1000 and at infinity, on the CPU and every
  GPU: in both Gaussian process estimators, with the optimizer and in saved models. Every kernel can be called,
  `kernel(X, Y=None, eval_gradient=False)`, and has `diag`, `is_stationary`, `clone_with_theta`, `hyperparameters` and
  `requires_vector_input`. The gradients are exact; scikit-learn takes those of `PairwiseKernel` and of `Matern` at a
  general `nu` by finite differences.
- Behaviour change: **`GaussianProcessClassifier` optimizes its kernel by default**, as scikit-learn does:
  `optimizer="fmin_l_bfgs_b"`, `n_restarts_optimizer` and `random_state` are served, each class of more than two with
  its own hyperparameters. `optimizer=None` keeps the kernel as given.
- Behaviour change: a `RidgeClassifierCV` with a `cv` and sample or class weights chooses its alpha by the weighted
  accuracy of the held-out rows, as scikit-learn does (it was the unweighted accuracy).
- **`Ridge(positive=True)`, `RidgeClassifier(positive=True)`** and `ridge_regression(positive=True)` force the
  coefficients to be non-negative, on the CPU and every GPU: the exact minimizer of the problem scikit-learn's 'lbfgs'
  solver approximates. `solver='lbfgs'`, `max_iter` and `tol` are read with it as there, `solver_` says 'lbfgs', and a
  fit that `max_iter` cuts warns. A saved `Ridge` keeps these settings.
- **`GradientBoostingClassifier` and `GradientBoostingRegressor` take `min_impurity_decrease`**, scikit-learn's
  weighted impurity decrease (with `subsample` below 1, over the rows each tree was fitted on), **and `ccp_alpha`**,
  minimal cost-complexity pruning of each stage's tree before its leaves are estimated. A classifier of more than two
  classes that sets either grows one tree per class each stage, as scikit-learn does (`n_trees_per_iteration_` is then
  the class count); otherwise its stages are one tree with a value per class, as before.
- **`GradientBoostingClassifier`, `GradientBoostingRegressor`, `HistGradientBoostingClassifier` and
  `HistGradientBoostingRegressor` take `warm_start=True`**: a refit with a larger `n_estimators` (`max_iter`) keeps the
  fitted stages and adds the rest, and on the same data gives the model one fit of that size gives, bit for bit, with
  `subsample` and `max_features` too. A smaller number raises scikit-learn's `ValueError`; another number of features
  or classes raises `ValueError`; the features keep the bins of the first fit. A saved model can be grown after a load.
- **`HistGradientBoostingClassifier` over more than two classes** grows one best-first tree per class each iteration, as
  scikit-learn does, and so does `GradientBoostingClassifier` with `min_samples_split`, `min_samples_leaf`,
  `min_weight_fraction_leaf` or `max_leaf_nodes` set, which were refused there or gave symmetric trees;
  `interaction_cst` is served with them. With `subsample` below 1, `min_weight_fraction_leaf` is of the weight each tree
  drew.
- **`GradientBoostingClassifier` and `HistGradientBoostingClassifier` over more than two classes start at the log of
  each class's (weighted) share**, as scikit-learn does, instead of at 0 (`init='zero'` keeps 0), and `init_` predicts
  one starting score per class. `HistGradientBoostingRegressor(loss='poisson')` starts at the log of the mean target.
  `GradientBoosting(boost_from_average=True)` is served for the MultiClass and Poisson losses.
- **`min_samples_split` of `GradientBoostingClassifier` and `GradientBoostingRegressor`** counts, with `subsample`
  below 1, the rows a tree drew, never a row of `sample_weight` 0, and a tree whose rows are fewer than it is one leaf,
  all as in scikit-learn.
- **`min_data_in_leaf` of `GradientBoosting`** counts, with `bootstrap_type='Bernoulli'` or `'Poisson'`, the rows a tree
  drew, as CatBoost's GPU training does.
- **`oob_scores_`, `oob_improvement_` and `oob_score_` of a `GradientBoostingClassifier` over more than two classes** are
  the multinomial loss over every class; the last class was left out of it.
- **`tree_.impurity` of a `DecisionTreeRegressor(criterion='poisson')`** and of each tree in a poisson forest's
  `estimators_` is each node's half Poisson deviance.
- **`GaussianProcessRegressor` answers its prior before `fit`**, as scikit-learn does: `predict` (with `return_std` or
  `return_cov`) and `sample_y` of an unfitted regressor, for `n_targets` targets. They raised an error.
- **`GaussianProcessClassifier.log_marginal_likelihood(theta, eval_gradient=True)`** gives the Laplace likelihood at any
  hyperparameters and, for two classes, its gradient; its `kernel_` now names the free hyperparameters (`theta`,
  `bounds`). For both Gaussian processes the method returns one number without `eval_gradient=True`, and
  `clone_kernel=False` moves `kernel_` to theta for the predictions after it, as in scikit-learn (it was ignored).
- **`GaussianProcessRegressor` fits a `y` of several targets**, one per column: one kernel and one factorization,
  `alpha_` and every prediction with a target axis, `normalize_y` per target and the likelihood summed over them.
- **`GaussianProcessClassifier(warm_start=True)`** starts the second of a fit's two mode searches from the first's
  solution, and each `log_marginal_likelihood(theta)` from the last one's, as scikit-learn does; nothing is kept from
  an earlier `fit`. A saved model keeps the setting and the last solution.
- **`QuantileRegressor` takes `solver_options`** by the names scikit-learn passes to SciPy's HiGHS solvers: 'maxiter'
  caps the solver's iterations, the three tolerances set its stopping tolerance (the smallest given), 'presolve' and
  `disp=False` change nothing; 'time_limit', `disp=True` and any other name are refused in words.
- **`NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighborsClassifier`,
  `RadiusNeighborsRegressor` and `DBSCAN` take `metric_params`**, and the metrics `'seuclidean'` and `'mahalanobis'`:
  `'minkowski'` reads `p` (it wins over the estimator's `p`) and `w`, one non-negative weight per feature;
  `'seuclidean'` reads `V`, the variances; `'mahalanobis'` reads `V`, the covariance matrix, or `VI`, its inverse. A
  key the metric does not have raises scikit-learn's `TypeError`; `effective_metric_params_` holds the values, and a
  saved model keeps them.
- **`DBSCAN` and `cluster.dbscan` take any Minkowski power above 0** with `metric='minkowski'` (`p`, or `p` in
  `DBSCAN`'s `metric_params`); a saved `DBSCAN` keeps its `p`.
- **`SpectralClustering`, `SpectralEmbedding` and `cluster.spectral_clustering` take `eigen_solver`**: `None` and
  `'arpack'`, a restarted Lanczos iteration, or `'lobpcg'`, LOBPCG without a preconditioner, the same on the CPU and
  every GPU (and `'amg'`, under "Algebraic multigrid" above). Each embedding vector now has
  scikit-learn's sign (its entry of the largest size is positive), whatever the solver.
- **`QNRegressor(warm_start=True)`** starts the quasi-Newton solver from the previous fit's coefficients and
  intercept, as `LogisticRegression(warm_start=True)` does; a refit on another number of features raises
  `ValueError`. **`LogisticRegression(warm_start=True)`** now raises scikit-learn's `ValueError` ("Initialization
  coef is of shape ...") when the refit's features or classes differ from the fitted `coef_`, where it started from
  zero without a word. Both keep the fitted coefficients when only `fit_intercept` changed between the fits (the
  intercept starts at the previous `intercept_`, at zero after a fit without one, or is dropped), as scikit-learn's
  `LogisticRegression` does, where they had started from zero.
- **`RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor` and
  `RandomTreesEmbedding` take `warm_start=True`**: a refit keeps the fitted trees and grows `n_estimators -
  len(estimators_)` more, as scikit-learn does, on the CPU and every GPU (the same tree builders; only the new trees
  are built). Each tree's draws come from `random_state` and its index, so a forest grown to `n_estimators` trees by
  warm fits holds the same trees, the same predictions and the same `feature_importances_` as one fitted cold with
  that `n_estimators`. A smaller `n_estimators` raises scikit-learn's `ValueError`; an unchanged one warns
  ("Warm-start fitting without increasing n_estimators does not fit new trees.") and fits nothing; with
  `class_weight='balanced'` every fit with `warm_start=True` gives scikit-learn's warning about that preset. The
  out-of-bag score covers every tree; `oob_score=True` set for a refit that adds none is computed over the fitted
  trees. A forest saved and loaded grows like a fitted one: the model file
  holds one more optional member, `importance_accumulator` (one float64 a feature, what the importances of the new
  trees are added to). A refit on another number of features, classes or outputs raises `ValueError`;
  growing a forest made from its arrays or loaded from an older model file raises `NotImplementedError`. The ExtraTrees estimators now also pass their fit warnings to
  the caller, as scikit-learn does: the partial out-of-bag warning ("Some inputs do not have OOB scores ...") was
  recorded and not shown. A fit with `warm_start=False` runs as before, and a fitted forest keeps no per-node split
  gains after its first `feature_importances_` read, as before.
- **`RandomForestClassifier` and `RandomForestRegressor`** take `max_samples` as an int, a number of rows; given with
  `bootstrap=False` it raises `ValueError`, as in scikit-learn.
- **`BaggingClassifier`, `BaggingRegressor`, `AdaBoostClassifier` and `AdaBoostRegressor`** honour their base tree's
  `ccp_alpha`, and the baggings its `min_weight_fraction_leaf`, on every route.
- **`VotingClassifier` and `VotingRegressor`** take one weight per listed estimator, also when some are dropped, as
  scikit-learn does.
- **`HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`** with `early_stopping="auto"` stop early when
  `fit` is given `X_val` and `y_val`, as scikit-learn documents it.
- **`GradientBoosting`** refuses `loss_alpha`, `loss_q`, `loss_delta`, `loss_variance_power` and `loss_border` with a
  loss that does not read them, and a negative `od_pvalue`, `od_wait` or `leaf_estimation_iterations`.
- **`metrics.log_loss`** reads `labels` with `sample_weight` too, and in sorted order; the pairwise distances refuse `p`
  with a metric that has none, and `model_selection.check_cv` refuses `random_state` without `shuffle`.
- **`IsolationForest(warm_start=True)`** keeps the fitted trees and grows the rest, as scikit-learn does; `max_samples_`
  and `offset_` are those of the last fit's data over every tree.
- **`oob_score=True`** is served for `RandomForestRegressor` with `sample_weight` and for `ExtraTrees*` on several
  outputs.
- **Parameters that do not change the result are accepted**, as scikit-learn code passes them: `verbose` (the forests,
  extra trees, isolation forest, `RandomTreesEmbedding`, the gradient boosting and histogram boosting estimators,
  `SVC`, `SVR`, the MLPs, the voting, stacking, bagging and one-vs-rest ensembles, `FeatureUnion`,
  `ColumnTransformer`, `Pipeline`, `ARIMA`, the HMMs, `ParticleFilter`, the krigings), `n_jobs` (the forests, extra
  trees, isolation forest, `RandomTreesEmbedding`, `GaussianProcessClassifier`), `copy_X` (`Lasso`, `ElasticNet`),
  `copy_X_train` (the Gaussian processes), `memory` (`Pipeline`, `AgglomerativeClustering`), `show_progress` (the
  Cox fitters) and `KernelDensity`'s `atol`, `rtol`, `breadth_first` and `leaf_size` (range-checked as scikit-learn
  does: the estimate is exact, which meets every tolerance). Nothing is printed and the fit is the same.

### The label -1 below a meta-estimator

- **A `SelfTrainingClassifier`, `LabelPropagation` or `LabelSpreading` inside a `Pipeline`, a search, a
  `MultiOutputClassifier` or a `ClassifierChain` reads the label -1 as "no label"**, as on its own and in scikit-learn. It
  was handed -1 as one more class and could predict it. A `SelfTrainingClassifier` inside a `CalibratedClassifierCV` too,
  and each output of a `MultiOutputClassifier` or a `ClassifierChain` over a search or a calibration of one, whichever
  labels it holds beside -1; a search over such a `MultiOutputClassifier` or `ClassifierChain`; a `CalibratedClassifierCV`
  with `ensemble=False` over a search, or over a `Pipeline` that ends in one, there too; and a fold, of a calibration or of a
  chain's `cv`, that holds no row of one of the labels.
- **A search inside another search, a calibration, a stack or a chain, fitted on a fold that holds no row of one of the
  labels**, scores by the labels themselves: a regression metric is served there (it was refused), `f1` and its kin read the
  label 1, a `class_weight` dict its own labels, and an outer `scoring=None` asks the inner search's own scorer.
- **A `BaggingClassifier` whose draw holds no row of one of the classes** is fitted, over every estimator: an estimator
  without `sample_weight` (a nearest neighbours classifier, a search) learns the classes its draw holds and its answers are
  added at those, as in scikit-learn. It was refused. With `oob_score=True` it is refused in words where scikit-learn raises:
  an estimator that knows two or more of the classes but not all.
- **A regressor's `score` is a float64 R² to its last digit**, whichever estimator composes it. Many were the float32
  number widened, right to seven digits.
- A `ClassifierChain` with `cv` and `chain_method='predict_proba'` takes an output of two labels and -1.
- `score` of a `MultiOutputClassifier`, a `MultiOutputRegressor` and a `ClassifierChain`, and AdaBoost's `staged_score`, are
  the library's one accuracy and R², so the last stage of `staged_score` is `score`'s own number; weights that sum to 0
  raise, as in scikit-learn.
- A `Pipeline` that ends in a `SelfTrainingClassifier` over a `FrozenEstimator` predicts the frozen classifier's labels.
- A `MultiOutputClassifier` takes a `SelfTrainingClassifier` or a `TunedThresholdClassifierCV` over a frozen classifier of
  other classes than an output's, a `ClassifierChain` of one output a search over one, and a `CalibratedClassifierCV` with
  `ensemble=False` a search over a frozen classifier of fewer classes than `y`.
- A hard `VotingClassifier` and a `StackingClassifier` over a frozen classifier with a label that is no class code fit, and
  raise at a `predict` which that label decides, as in scikit-learn. They refused the fit.

### Meta-estimators over any estimator scikit-learn takes

- **`AdaBoostClassifier` boosts any classifier whose `fit` takes `sample_weight`, and `AdaBoostRegressor` any estimator.**
  Another one is refused in scikit-learn's words. They took decision trees alone.
- **`CalibratedClassifierCV.fit` takes `sample_weight`**, for the estimator where its `fit` does (a warning says so where it
  does not) and for the sigmoid and isotonic calibrators.
- **A classifier in `BaggingRegressor`, `AdaBoostRegressor`, `MultiOutputRegressor`, `RegressorChain` or
  `TransformedTargetRegressor`** takes the distinct whole numbers of its target for classes and answers them, as in
  scikit-learn; a target of fractions is refused in the classifier's words. A search over a classifier there chooses its
  settings for each target it is fitted on, and a classifier that fits several outputs at once takes a target of several
  columns.
- **AdaBoost's rounds** keep every positive weight at float64's eps or above, and stop with a warning where the weights
  overflow, as in scikit-learn.
- **`Pipeline.fit`, `fit_transform` and `fit_predict` take `stepname__keyword`** for every keyword of a step's `fit`, at any
  depth of Pipelines: `clf__sample_weight`, `sgd__coef_init`, `boost__X_val`. Below a search a step takes `sample_weight`
  alone.
- **A `LogisticRegressionCV` with a `scoring` below a search, an `RFE` or a `FrozenEstimator`, and a search or an `RFECV` with
  a `scoring` of its own**, score labels the fit did not see.
- **`RFE`, `RFECV`, `SelectFromModel` and `SequentialFeatureSelector` take a NaN in `X` where their estimator does.** At
  `transform` and `predict` a Pipeline takes none, as in scikit-learn.
- **`OneVsOneClassifier` and `OneVsRestClassifier` over a regressor that answers float64** compare its own numbers, not their
  float32 roundings.
- **A second `fit` of a `StackingClassifier` or `StackingRegressor` with `cv='prefit'`, a `SelectFromModel(prefit=True)`, a
  `TunedThresholdClassifierCV(cv='prefit')` or a `CalibratedClassifierCV` over a `FrozenEstimator` keeps the fitted copies
  the first one made** of the estimators it was given, and what they hold on a GPU, in the place of copying each again.
  `execution_` of the two stacking classes says how many were kept and how many copied. A `FrozenEstimator` step keeps
  its fitted copy when its `Pipeline` is fitted again, and a search's refit takes the copy one of its folds held.
- **A `TargetEncoder` step's cross-fitted training output and an `IterativeImputer` step's imputed training rows (with
  its default estimator) stay on the GPU inside a `Pipeline`** when the next step reads them there. The Kernel and
  Permutation explainers read a random forest's values and class probabilities on the GPU where the forest predicts by
  groves, on one GPU or several.
- **`KernelExplainer` and `PermutationExplainer` read the values and class probabilities of nearly every other model on
  the GPU too**: gradient boosting, DART, imported trees, nearest and radius neighbors, `NearestCentroid`, SVC, SVR,
  kernel ridge, Gaussian processes, naive Bayes, discriminant analysis, the neural networks, PLS, isotonic regression,
  `SVGP`, `LabelPropagation`, the dummies, and a `Pipeline`, `RFE`, search, stack, `FrozenEstimator` or
  `TransformedTargetRegressor` over one of them. Their `execution_` is one integer: how many times the model's outputs, or a step of a prediction, came to
  host memory first. Class labels and integer answers still do.
- **More steps leave their output on the GPU for the next step of a `Pipeline` or a `FeatureUnion`**: `PCA`,
  `TruncatedSVD`, the other matrix decompositions, `Isomap`, `LocallyLinearEmbedding`, `Nystroem`, `RBFSampler`, the
  k-means classes' distances, `KernelPCA`, `KernelCenterer`, `PolynomialCountSketch`, `AdditiveChi2Sampler`,
  `SkewedChi2Sampler`, `KNNImputer`, and the column selectors `RFE`, `RFECV`, `SelectFromModel` and
  `SequentialFeatureSelector`. What the fit of `NMF`, `MiniBatchNMF`, `DictionaryLearning`, `Isomap` or
  `LocallyLinearEmbedding` answers of its training rows stays there too, as a step or as an entry of a `FeatureUnion`.

### A frozen classifier inside a meta-estimator

- **A `FrozenEstimator` whose classifier was fitted on other classes than `y` holds is read as scikit-learn reads it**,
  directly, at the end of a `Pipeline` or below a search. Its class k was given the name of `y`'s class k whenever the
  two had as many classes. `SelfTrainingClassifier`, `FixedThresholdClassifier`, `TunedThresholdClassifierCV`,
  `MultiOutputClassifier` and `ClassifierChain` now predict its own labels; a hard `VotingClassifier`, a
  `BaggingClassifier` of an estimator without `predict_proba`, a `OneVsOneClassifier`'s votes and a
  `StackingClassifier` with `stack_method='predict'` read the labels it predicts. A `y` whose classes the
  meta-estimator cannot read it by is refused in words.
- `VotingClassifier`, `BaggingClassifier`, `StackingClassifier`, `OneVsRestClassifier`, `OneVsOneClassifier`,
  `OutputCodeClassifier`, `SelfTrainingClassifier` and `TunedThresholdClassifierCV` over a search over a frozen
  classifier take such a `y` too, and a search takes a `SelfTrainingClassifier` or a threshold classifier over one.
- `OneVsRestClassifier`, `OneVsOneClassifier` and `OutputCodeClassifier` take a frozen classifier of three or more classes
  that has no `decision_function`, `StackingClassifier` a frozen final estimator of fewer classes than `y`, and
  `CalibratedClassifierCV` a frozen classifier of some of `y`'s classes.
- `SelfTrainingClassifier.transduction_` holds the labels of `y` that a frozen classifier never saw.
- `StackingClassifier` with `stack_method='predict'` stacks a frozen classifier's own labels when `y` holds the same ones
  too, and `estimators_` over a frozen classifier name its own classes.
- A column-vector `y` given to a `VotingClassifier`, a `BaggingClassifier` or a one-vs-rest classifier over a search or a
  frozen classifier is raveled with the `DataConversionWarning` every other estimator gives.

### Saved models

- **`save` and `load`** serve the feature selectors (`VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `SelectFpr`,
  `SelectFdr`, `SelectFwe`, `GenericUnivariateSelect`), every preprocessing class (`RobustScaler`, `OneHotEncoder`,
  `SimpleImputer`, `KBinsDiscretizer`, `Scrublet`, ...) and `OneVsOneClassifier`, `OutputCodeClassifier`,
  `ClassifierChain`, `RegressorChain`, `SelfTrainingClassifier`, `FixedThresholdClassifier`,
  `TunedThresholdClassifierCV` and `FrozenEstimator`. A saved `RFECV` or `SequentialFeatureSelector` loads.
- `save` and `load` serve every estimator with a `fit`: also `RidgeCV`, `RidgeClassifier`, `LogisticRegressionCV`,
  `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor`, the naive Bayes classes, `LinearSVC`, `SGDClassifier`, `NMF`,
  `MiniBatchKMeans`, the survival and forecasting classes, the text vectorizers and the others that had none. A pickled
  text vectorizer keeps its vocabulary, and a saved `ImportedTreeModel` loads.
- The model file of `GaussianProcessRegressor` and `GaussianProcessClassifier` keeps which kernel hyperparameters are
  free and their bounds, every setting, and the regressor's `y_train_`, `nb_` and `optimizer_runs_`: a loaded model
  answers `kernel_.theta`, `kernel_.bounds` and `log_marginal_likelihood(theta)`, and fits again as the saved one would.
- A selector that keeps no column answers `transform` with an array of no column, as scikit-learn does, also inside a
  `FeatureUnion`; `inverse_transform` of such an array is refused in scikit-learn's words. So does a `SimpleImputer`
  whose every column was empty at fit and a `OneHotEncoder` that drops its only category. A `Pipeline` step given an
  array of no column refuses it as scikit-learn's `check_array` does.
- The model file of a preprocessing class, a selector or a meta-estimator keeps the column names of the fit
  (`feature_names_in_`) and whether `y` was an n x 1 array, and two saves of one fitted model are the same bytes. So
  does the model file of every other estimator, with `input_copied_`.
- A model file or a pickle of `Theta`, `AutoTheta`, `OptimizedTheta`, `DynamicTheta`, `DynamicOptimizedTheta` or `ETS`
  loads as a model that predicts. A loaded `STL`, `GARCH` or `VAR` holds the saved fit and is not fitted again, so
  `fit(inner_iter, outer_iter)` and `fit(horizon)` are kept. A loaded `AutoARIMA` keeps `trace_`, a loaded
  `MiniBatchKMeans` goes on with `partial_fit` where the saved one was, a loaded `BayesianGaussianMixture` with
  `warm_start=True` starts from its last fit, `OneClassSVM` keeps `shape_fit_`, and `HistGradientBoosting*` keeps
  `do_early_stopping_`. A naive Bayes or discriminant model fitted on class codes predicts int32 after a load too.
- `KNeighborsClassifier`, `RandomForestClassifier`, `DecisionTreeClassifier` and `ExtraTreesClassifier` fitted on
  several outputs of float labels are saved and loaded with each output's classes, and so is a `KNeighborsClassifier`
  fitted on one output of float labels or of int64 labels beyond int32.
- `NearestNeighbors`, `KNeighborsClassifier` and `KNeighborsRegressor` save the format `mojolearn-knn-2`; a file of
  `mojolearn-knn-1` or of `RadiusNeighbors` (`mojolearn-radius-1`) is refused by its version: fit and save again.
- Every model file format is read in the version this library writes. A `UMAP` file of `mojolearn-umap-1` and an
  `HDBSCAN` file of `mojolearn-hdbscan-2`, which 0.9.1 wrote, and the earlier `mojolearn-hdbscan-1` and `-3`,
  `mojolearn-iforest-1` and `mojolearn-linear-1` are refused in words that name the format found and the one read.
- `Harmony` reads a batch matrix of several covariates given column by column (R, Julia, MATLAB) by its columns.
- A damaged saved model whose class count, or count of classes per output, is larger than its file can hold is refused in
  words before memory is taken for it. The model file of a `StandardScaler` that keeps neither a mean nor a scale names
  its columns.
- A damaged saved model is refused in more places before anything of it is used: bytes after a section's last item, a
  yes or no word that is neither, a Gaussian process classifier whose kernel has no term, and a saved
  `ImportedTreeModel` without its model's text, which is never read from the path instead.
- An `ImportedTreeModel` made from `model_file` reads the file once: a saved one loads, a clone is made and a
  `set_params` of another parameter takes effect without the file. `set_params(model_file=...)` reads the new model.
- `set_params` on a fitted text vectorizer keeps its vocabulary; `TfidfVectorizer` applies a new `norm`, `use_idf` or
  `sublinear_tf` at the next fit, as scikit-learn does. `set_params` on a fitted `RadiusNeighborsClassifier` or
  `KNeighborsClassifier` of several outputs, `GradientBoosting*` (`max_features_`, `oob_scores_`) and `ARIMA` keeps the
  whole fit.
- A saved Gaussian process or preprocessing model of an earlier version is refused by name; fit it again.
- A saved `HighlyVariableGenes` selects the same genes of a CSR matrix after it is loaded.
- `MeanShift` and `cluster.mean_shift` take an estimated bandwidth of 0 (few rows, or many equal ones) as
  scikit-learn does: every distinct row is a center.
- `inspection.partial_dependence` takes `features` as one column number.
- **`inspection.partial_dependence(method='recursion')`** reads the partial dependence from the fitted trees of
  `DecisionTreeRegressor`, `RandomForestRegressor`, `GradientBoosting*` and `HistGradientBoosting*`, and
  `method='auto'` picks it for them, as scikit-learn does; for the boosting classes the answer is then the raw score
  without the constant the boosting starts from. `TreeExplainer` explains a `GradientBoostingClassifier` of more than
  two classes without background data.

### Tree importances

- Every fitted `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor` and
  decision tree serves `feature_importances_` on the CPU as on the GPU (a CPU fit that was not asked for importances
  at fit time stopped the model's export). Each tree in `estimators_` serves its own `feature_importances_` (its
  normalized vector, as scikit-learn's), and a saved model keeps them.
- The importances are computed by one body on every device: the same bits on the CPU and every GPU.

### Special functions and statistics

- **67 more distributions of `stats`**: 56 continuous ones, from `alpha` to `wrapcauchy`, with every method of the others,
  `fit` and `nnlf`, and by name in `ks_1samp`, `kstest` and `cramervonmises`; and the discrete `betabinom`, `betanbinom`,
  `boltzmann`, `dlaplace`, `logser`, `nhypergeom`, `planck`, `skellam`, `yulesimon`, `zipf` and `zipfian`.
- **Distributions as objects in `stats`**, with SciPy's names: `Normal`, `Uniform`, `Logistic`, `Binomial` and
  `make_distribution(stats.gamma)(a=2)`, moved and scaled with `+`, `-`, `*` and `/`, cut with `truncate`, and mapped with `abs`,
  `exp`, `log` and `order_statistic`; `Mixture`; `rv_histogram` and `rv_discrete(values=(xk, pk))`; and `rv_continuous` of a
  density of your own, given as a saved program: its cdf is the integral, its quantiles the roots.
- **Censored data**: `stats.CensoredData` (left, right and interval) in the `fit` of every continuous distribution, the
  fifteen new ones below among them.
- **`make_distribution` takes the new distributions too**, with a fourth shape parameter for `gausshyper` and
  `dpareto_lognorm`; `levy_stable`, `nchypergeom_fisher`, `nchypergeom_wallenius` and `poisson_binom` are refused as SciPy's.
- **`stats.Covariance`**, given by a diagonal, a precision matrix, a Cholesky factor or an eigendecomposition, for
  `stats.multivariate_normal`, which then uses that factor as it is.
- **`stats.FitError`, `stats.NearConstantInputWarning`, `stats.DegenerateDataWarning` and `stats.qmc.QMCEngine`**: a fit that
  ends outside its parameters raises `FitError` (a `RuntimeError`), `pearsonr` says when an input is nearly constant, and
  `bootstrap` when its interval cannot be calculated.
- **15 more distributions of `stats`**: `irwinhall`, `ksone`, `kstwo`, `landau`, `norminvgauss`, `geninvgauss`, `genhyperbolic`,
  `gausshyper`, `dpareto_lognorm`, `studentized_range` and `levy_stable` (with `parameterization='S1'` or `'S0'`), the discrete
  `poisson_binom`, `nchypergeom_fisher` and `nchypergeom_wallenius`, and `uniform_direction`.
  The continuous ones have `fit` (`irwinhall`'s is an addition: SciPy raises `NotImplementedError`) and `nnlf`, and go by name in `ks_1samp`, `kstest` and
  `cramervonmises`; `poisson_binom`'s `p` takes a batch of lists along its leading axes.
- **`stats.matrix_t`, `stats.normal_inverse_gamma` and `stats.random_table`**, with a frozen form each.
- **`stats.gaussian_kde`**, an object with SciPy's methods: the density and its logarithm, its integrals over a box, against a
  normal density and against another one, `resample`, `marginal`, `set_bandwidth`, and `inv_cov` and `n`.
- **`stats.multiscale_graphcorr` takes a distance by name**: `'sqeuclidean'`, `'cityblock'` and `'chebyshev'` beside
  `'euclidean'`.
- **`stats.fit`**: a distribution's parameters inside bounds by differential evolution, laws on whole numbers and whole-number
  parameters too, by likelihood or by spacings (`method='mse'`), with a result that has `nllf()`.
- **More tests and estimates in `stats`**: `bws_test`, `spearmanrho`, `multiscale_graphcorr`, `monte_carlo_test`, `power`,
  `quantile` with SciPy 1.18's sixteen definitions and weights, `estimated_cdf`, `mvsdist`, and `sobol_indices` of a function
  (a program, or `'ishigami'` and `'sobol_g'`) or of its values, whose result has `bootstrap()`.
- **`stats.BootstrapMethod`**, for `pearsonr(x, y).confidence_interval(method=...)`.
- **`stats.logrank` takes a `CensoredData`** with right-censored times for x or y.
- **`stats.multinomial`, `stats.dirichlet_multinomial` and `stats.multivariate_hypergeom` take arrays**: several numbers of trials and
  several vectors of parameters a call, broadcast together.
- **`method=` takes a `PermutationMethod` or a `MonteCarloMethod`** in `pearsonr` and `chi2_contingency` too, a
  `PermutationMethod` in `ansari`, `chatterjeexi` and `anderson_ksamp`, and a `MonteCarloMethod` in `anderson`.
- **`stats.bayes_mvs`**, the posterior mean and interval of a sample's mean, variance and standard deviation, each a pair (center,
  (lower, upper)) as SciPy's.
- **`stats.skewtest` and `stats.kurtosistest`**, the two halves of `normaltest`, with `alternative`.
- **Power transforms and probability plots in `stats`**: `boxcox` and `yeojohnson` with their `_llf`, `_normmax` and `_normplot`,
  `probplot`, `ppcc_max` and `ppcc_plot` (the points of each plot; nothing is drawn); the estimates `lmoment`, `expectile`,
  `sigmaclip` and `obrientransform`; the tests `poisson_means_test` and `logrank`; `stats.contingency.relative_risk` and
  `odds_ratio`, each result with its `confidence_interval`.
- **The incomplete beta function at large shapes** (`special.betainc`, `betaincc`, `stdtr`, `fdtr`, `fdtrc`, the
  Student, F, beta and binomial tails of `stats` and of every statistics test) takes the large-parameter forms SciPy
  takes there: the uniform asymptotic expansion for both shapes large near the mean and the expansion in one large
  shape, so `stdtr` at a trillion degrees of freedom and `fdtr(1e8, 1e8, 1)` give SciPy's digits.
- **`stats.spearmanr(x, y)`** with two 1-D arrays answers the correlation of the two.
- **Kriging's `variogram_parameters` list** is `[sill, range, nugget]` with the full sill first, as PyKrige reads it (the
  first entry was taken as the partial sill); a dict still names `psill` or `sill`.
- **Kriging with the `hole-effect` model** in two and three dimensions solves the kriging system as PyKrige does (a
  matrix that is not positive definite was refused), for every data point and in a moving window. As in PyKrige, a
  variance can then be negative.
- **`DiffusionMap`** keeps the eigenvalues of largest magnitude, a negative one included, listed in decreasing order, as
  Scanpy's `tl.diffmap` does (it kept the largest values).
- **`ProphetForecaster`** fitted on a constant series keeps the initial line and forecasts the constant exactly, as
  Prophet does (it ran the optimizer, whose objective has no minimum there).
- **`logistic_inference`** accepts a `LogisticRegression` at its default `penalty` (scikit-learn 1.9's
  `penalty='deprecated'`, read as the estimator reads it: `l2` for `l1_ratio=0`).
- **Pharmacometrics fits** (`FOCEI`, `SAEM`'s FOCEI step) stop as converged where the line search can no longer
  decrease the objective within its resolution.

### Iteration histories

- **`store_history=True`** on `LogisticRegression`, `QNRegressor`, `LinearSVC`, `LinearSVR`, the six SGD estimators,
  `KMeans`, `MiniBatchKMeans`, `BisectingKMeans`, `TSNE`, `NMF`, `FastICA`, `LatentDirichletAllocation`, `MDS`,
  `SelfOrganizingMap`, `PageRank`, `Louvain` and `Leiden` keeps the values each iteration's stopping test computed in
  `history_` (one row per iteration, the stopping test's value first; saved with the model). `KMeans` keeps one row
  per Lloyd iteration of every restart. The default, False, adds no work to a fit.
- **`lower_bounds_`** of `GaussianMixture` and `BayesianGaussianMixture` is saved with the model.
- **`fit_status_`** of `SVC`, `SVR` and `OneClassSVM` is 1 when the solver stopped at `max_iter`, as scikit-learn's.
- **`optimize.minimize`** answers SciPy's `njev` for L-BFGS-B and SLSQP.

### Neural networks

- **A program run on GPU tensors returns outputs made by Mojolearn on the same GPU, in every language.** On the
  NVIDIA and AMD libraries, `run_torch` (and `mojolearn.adapters.max.run`) on CUDA / ROCm tensors gives the inputs
  only; Mojolearn makes each output on the inputs' device and hands it to the caller's framework through DLPack,
  without a copy (`torch.from_dlpack`, MAX's `Buffer.from_dlpack`). Through the C interface (version 17) such a run
  answers result fields that live on the device, handed out by `mojolearn_result_dlpack` as CUDA / ROCm tensors and
  freed with the result; a caller that keeps its own output buffers gives them after the inputs, each marked
  `MOJOLEARN_ARRAY_INOUT`. Each input is still copied once on the device into the program, and each output once on
  the device into its buffer; nothing crosses host memory.
- **A GPU tensor is given to a model as its DLPack tensor, in every language, and the run waits on the caller's
  stream.** Through the C interface a model's array, X, y or sample weight may be the `DLManagedTensor *` itself
  (`MOJOLEARN_LAYOUT_DLPACK`): Mojolearn reads its device, type and shape at the call and releases what it made from
  it when the call ends; the caller-filled `mojolearn_device_array` record is no longer part of the interface. A run
  takes `stream=` (the CUDA / HIP stream that wrote the inputs, as an integer) and waits on it itself, so the caller
  no longer synchronizes its framework: Python passes PyTorch's current stream. C++ (`mojolearn::DLPackTensor`,
  `Input::dlpack`, `Outputs::take_dlpack`), Rust (`DlpackTensor`, `Outputs::take_dlpack`), Go (`OwnDLPack`,
  `*DLPackTensor`), Julia (`DLPackOwner`, `dlpack_out`, `release!`), R (`dlpack_tensor()`, `dlpack_out()`,
  `dlpack_free()`, `dlpack_release()`), Lean (`DLPackTensor.own`, `NDArray.ofDLPack`) and Mojo (`DLPackTensor`,
  `result_dlpack`) own a tensor, free it exactly once when the owner ends (one tensor may be lent to any number of
  calls) and answer a run's device outputs as such owners. MATLAB refuses a `gpuArray` in words naming `gather`. The
  Triton backend lends Triton's GPU buffers the same way. A run given `stream=` with host arrays is refused in words,
  and a refused device run finishes its queued copies before it returns.
- **One way to hand a DLPack tensor over, functions included.** A function's array takes the tensor itself too
  (`MOJOLEARN_LAYOUT_DLPACK`), so `mojolearn_dlpack_describe` and the per-language described types (C++
  `Input::dlpack(managed, versioned)`, Rust `Dlpack`, Go `DescribeDLPack`, Julia `DLPackTensor`) are removed:
  every language's DLPack owner goes wherever an array goes. `mojolearn_function_call_form` takes the call's array
  addresses and reads each tensor's shape itself. Every language makes a CPU DLPack tensor over its own host array
  through the library (C++ `mojolearn::dlpack_lend`, Rust `DlpackTensor::lend`, Go `LendDLPack`, Julia, R and Mojo
  `dlpack_lend`, Lean `DLPackTensor.lend`, Python `mojolearn.dlpack_lend`), owned and freed once like any tensor;
  Rust's `DlpackTensor::lend` is safe (the tensor borrows the array). `mojolearn_function_output_dtypes` refuses a
  strided or DLPack array's word (its element type is inside the array): size such a call with
  `mojolearn_function_call_form`.
- **`Program.io_layout()` / `ImportedProgram.io_layout()`** give each input's and output's rank, extents, element
  type, element bytes and byte count as integer rows, with the names, so a caller sizes its own output buffers
  without reading a JSON description. It replaces `ImportedProgram.io`, the same description as a JSON document,
  which is removed in every language; Python's `ImportedProgram.inputs` and `.outputs` are read from `io_layout`
  and are lists of `(name, shape, dtype)` tuples.

- **An optimizer given `model.parameters()` trains the model.** `optim.Adam(model.parameters())` (or
  `named_parameters()`, any of the twelve optimizers) steps the `Sequential`'s own parameters in place, as in PyTorch:
  each `step`, `step_accumulated`, `step_device`, `params_to_host`, `GradScaler.step` or `step_all_reduce` writes the
  model's own storage (nothing is copied), the next `predict`, `state_dict` or `fit` sees the new weights, and a `fit`
  or `train_step` in between is seen by the next step. Several optimizers may step one model. Before, the optimizer
  stepped copies and the model never changed. In every language the same form is the optimizer's construction
  keyword `module=model`. A bound step takes the gradient as one flat vector in the model's parameter order, as
  `loss_and_grads` returns it (`loss, g = model.loss_and_grads(X, y); opt.step(g)`); per-tensor gradients are
  refused. Iterating `parameters()` yields read-only copies taken at the call; a copy given to an optimizer as an
  array raises instead of being stepped.
- **On a GPU, an optimizer given `model.parameters()` steps the model where its parameters live.** The step runs in
  the model's own library on its training-session device buffers, with the optimizer's state (momentum, Adam's
  moments, the step count) kept there between steps: a step from a device gradient moves nothing between the host and
  the GPU and allocates nothing (the same kernels, and the same launches, as the model's own `train_step` optimizer
  step). A device gradient is a CUDA or ROCm array on the library's GPU given to `step` (a PyTorch tensor through
  DLPack), or the gradient `grads_to_device` put there for `step_device()`; a host gradient is copied to the GPU
  once per step. Before, every bound step on a GPU copied the whole model to the GPU and back. A gradient on another
  device than the model's is refused in words. All twelve optimizers and `GradScaler` (unscale, then step) take
  this form; several optimizers over one model and one optimizer over several models too. `params_to_device` /
  `params_to_host` of a bound optimizer now open and settle the model's session (it keeps no copy of the
  parameters); its `param_device` is refused in words (read the model's own `parameters()` instead). The CPU library
  runs the same body on the model's own arrays, so both give the same bits. A step with `max_norm` makes no wait of
  its own on the GPU (the clip's scale is applied there; `total_norm` is read after the step).
- **SGD, Adam and AdamW have one element update.** The model's own `fit` / `train_step` optimizer, an optimizer given
  `model.parameters()` and the optimizer over arrays compute the same update word for word (PyTorch's rule: L2 weight
  decay into the gradient, AdamW's decay on the parameter, bias corrections as step scalars, `eps` outside the square
  root, the momentum buffer started as the first gradient), so an optimizer over `model.parameters()` steps exactly
  as the same optimizer over arrays (the same bias corrections too). Bits change on every device together for the
  compiled fit's SGD with momentum, Adam and AdamW (which of each moment's two products is rounded before the sum).
- **Every language: `module=model` takes one model** where it took a list, and **`groups=`** takes parameter groups
  over the models as `ParamGroup` specifications (`params` the group's count of tensors, model after model, and its
  own options), the form of PyTorch's `param_groups` for the languages without dictionaries. Every optimizer steps its
  groups where the model's parameters live, each group with its own learning rate, options, `maximize` and step count;
  over a model `step_device`, `step_accumulated` and `grads_to_device` take groups too. `bind_params(groups=)` takes the
  groups of every optimizer over arrays (it took them for `SGD`, `Adam` and `AdamW`).
- **`RAdam` and `Adadelta` step a model**: `optim.RAdam(model.parameters())` (every language: `module=model`), with
  `state_dict`, `load_state_dict`, parameter groups and `maximize`, by the update `Sequential.fit` uses. Made without
  parameters they stay `Sequential.configure`'s settings. They step float32 parameter arrays in place too, as every
  other optimizer.
- **An optimizer over a model answers and takes its state in PyTorch's layout**: a linear layer's buffers are
  `(out, in)`, Adafactor's `row_var` and `col_var` are PyTorch's, told by the layer's kind, so a PyTorch optimizer's
  saved state loads as it is, a square layer's included. A buffer of another shape is refused in words. Before, the
  buffers were in the model's stored `(in, out)`.
- **`max_norm` over a model clips as the array optimizers do** (each tensor's norm, then the norm of the norms, in the
  optimizer contract's order), so a clipped step over `model.parameters()` has the bits of the same step over arrays.
- **LAMB's `max_grad_norm` is one norm over every parameter group**, as timm's: a grouped LAMB clipped each group by
  its own norm, over arrays and over a model. Bits change for a grouped LAMB whose gradient is clipped.
- `max_norm` given through `GradScaler.step` or `step_all_reduce` to an optimizer whose step takes none (every one but
  SGD, Adam and AdamW) is refused in words; it was ignored.
- A read-only GPU gradient is read by a step over a model; only a step that writes the gradient (`max_norm`,
  `GradScaler`) refuses it.
- **`parameters(recurse=True)` and `named_parameters(prefix='', recurse=True, remove_duplicate=True)`** take
  PyTorch's arguments.
- **`nn.CrossEntropyLoss(ignore_index=-100)`** and `nn.NLLLoss` show PyTorch's default (`Sequential.compile`'s was
  `None`, which already meant -100).
- **`nn.CrossEntropyLoss(weight=...)`** and `nn.NLLLoss(weight=...)` weight the classes as PyTorch's `weight`: each
  sample's loss is scaled by its class's weight and the mean divides by the sum of the weights of the targets that
  are not ignored. The weights are saved and restored with the model (checkpoints and recipes). Float32 models; a
  fit with `devices=` refuses them. Bits change only for models configured with a class weight.
- **`Sequential.conv1d` / `conv2d` take PyTorch's order**: `conv2d(out_channels, kernel_size, stride=1, padding=0,
  dilation=1, groups=1, bias=True, padding_mode='zeros')`, as `torch.nn.LazyConv2d` (the input channels come from the
  previous layer). The fifth positional argument was `bias` and is now `dilation`. `dilation` is served (on the CPU
  and every GPU, in training and prediction), `padding` also takes `'valid'` and `'same'` (stride 1; an odd
  `dilation * (kernel_size - 1)` is refused, where PyTorch pads unevenly), and `padding_mode` takes `'zeros'` (the
  other modes are refused). Bits of models with dilation 1 are unchanged.
- **`mojolearn.nn` and `Sequential(*layers)`, as PyTorch's `nn.Sequential`.** `nn.Sequential(nn.Linear(784, 128),
  nn.ReLU(), nn.Linear(128, 10))` builds the same model as `Sequential().linear(128).relu().linear(10)`: each layer
  class is made from its layer method's row, with the same parameter names, defaults and order, and is admitted by
  the method's own code, so the two forms give the same bits. The classes follow PyTorch's names and signatures:
  `Linear(in_features, out_features, bias=True)` and `LazyLinear(out_features, bias=True)`, the activations (`ReLU`,
  `GELU`, `LeakyReLU`, `SiLU`, ... with PyTorch's `inplace`, accepted), `Dropout(p=0.5)`, `Flatten`, `LazyConv1d` /
  `LazyConv2d` / `LazyConv3d`, `ConvTranspose1d` and the lazy transposed convolutions, the 3-D pools, the adaptive
  1-D and 3-D pools, `BatchNorm3d`, `InstanceNorm1d` / `2d` / `3d`, `GroupNorm`, `RMSNorm`, the padding layers,
  `PixelShuffle` and `PixelUnshuffle`; `Conv3d`, `ConvTranspose2d`, `ConvTranspose3d`, `Upsample`, `AFNO2D` and
  `Sequential` are in `mojolearn.nn` too. A declared input size (`Linear`'s `in_features`, a convolution's
  `in_channels`) is checked against the input the layer gets: when it is added if the model's input is known, else
  when the model is first fitted or used (it was refused when the input was not known). A layer object declares a
  layer; the model owns its parameters. A module with its own Python `forward` is refused, naming `torch.onnx.export`.
  `len(model)` and `model[i]` read `model.layers`. In R the classes are `nn_linear()`, `nn_relu()`, `nn_lazy_conv2d()`, ...
- **The standalone layers are `Sequential` layers too** (one class per layer name, as PyTorch's one `nn.Conv2d`):
  `nn.Conv2d`, `nn.Conv1d`, `nn.MaxPool2d` / `AvgPool2d` / `MaxPool1d` / `AvgPool1d`, `nn.BatchNorm2d` /
  `BatchNorm1d`, `nn.AdaptiveAvgPool2d` / `AdaptiveMaxPool2d`, `nn.LayerNorm` and `nn.Embedding` keep their own
  `forward`, `backward` and `state_dict` and, given to `Sequential(...)` or `append`, declare the Sequential layer of
  the same operation (`in_channels` and `normalized_shape` checked as a declared size). A setting the Sequential layer
  does not serve (a non-square kernel, unequal padding, a padding mode other than `'zeros'`, padding of a 2-D pool,
  `ceil_mode`, `momentum=None`, a LayerNorm over several axes, Embedding's `padding_idx` or given table) is refused in
  words. The model initializes the layer from its own seed; a standalone layer's weights are not carried (load them
  with `load_state_dict`). These classes are also in `mojolearn.nn`.
- **`batch_first` is served both ways, PyTorch's default `False`.** `lstm`, `gru`, `rnn`, `multihead_attention`,
  `transformer_encoder_layer` and `transformer_decoder_layer` take `batch_first` (False by default, as PyTorch; it was
  True only, False refused). It is the input layout of the model's tensor calls, `forward`, `train_step`,
  `loss_and_grads` and `evaluate`: with False their `X` is `(length, batch, features)` (and a rank-2 `X` of token ids
  `(length, batch)` when the model begins with an embedding), read transposed by the input's own cast on the
  device (no copy, no extra pass); with True it is `(batch, length, features)`. `fit`, `predict` and `predict_proba`
  take one row per sample, `(n_samples, length, features)`, either way, and every output is one row per sample.
  The sequence layers of one model take one value (mixed values are refused). `train_steps` of a `batch_first=False`
  model is refused in words (call `train_step` once per batch). Bits are unchanged for `batch_first=True` models.
- **`lstm`, `gru` and `rnn` take PyTorch's argument order**: `lstm(hidden_size, num_layers=1, bias=True,
  batch_first=False, dropout=0.0, bidirectional=False, proj_size=0, *, output='sequence')`, `gru(...)` without
  `proj_size`, `rnn(hidden_size, num_layers=1, nonlinearity='tanh', bias=True, batch_first=False, ...)` (was
  `(hidden_size, num_layers, bidirectional, dropout, output[, proj_size])`); `bias=False` and
  `nonlinearity='relu'` are refused in words. `nn.LSTM`, `nn.GRU`, `nn.RNN` (with PyTorch's required
  `input_size`, checked against the previous layer), `nn.MultiheadAttention`, `nn.TransformerEncoderLayer` and
  `nn.TransformerDecoderLayer` are layer classes for `Sequential(...)`; as layers of a Sequential they return their
  output, not PyTorch's `(output, state)` pair.
- **A branch's declared input size is checked**: `parallel`, `residual_block`, `gated`, `transformer_encoder` and
  `transformer_decoder` keep the declared sizes their nested Sequentials could not check yet (a `Linear(5, 2)` in a
  branch given 3 features is refused when the model is built; it ran before), and their sequence layers' layout.
- **Julia: `Sequential.eval` is not offered** (every Julia module binds its own `eval`); `train(model, false)` is the
  same call.
- **`Sequential.add(kind)` is `append(module)`**, PyTorch's name; it takes a layer object or a layer method's name.
- **`Sequential.linear(units)` is `linear(out_features)`**, PyTorch's name; `dropout(p)` defaults to `p=0.5`.
- **`Sequential(numeric_mode)` is keyword-only** (`Sequential(numeric_mode='fast')`): the positional arguments are the
  layers.
- **Sequential initializes its layers as PyTorch does**: `linear`, `conv1d` and `conv2d` draw weight and bias from
  U(-1/sqrt(fan_in), 1/sqrt(fan_in)) (PyTorch's `reset_parameters`; was Glorot's sqrt(6 / (fan_in + fan_out))),
  `embedding` draws N(0, 1) (was Glorot's uniform), and `attention`'s projections U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
  The draws are Mojolearn's seeded streams, the same on every device; PyTorch's generator gives other numbers from the
  same distributions. Bits change for every Sequential and UNet model fitted from its initial weights.
- **`Sequential.compile` is `configure`** (PyTorch has no `compile` of this meaning; `torch.compile` compiles a
  graph), and **`configure` takes objects**: `configure(loss, optimizer, scheduler=None, *, max_grad_norm=None,
  clip_grad_value=None, accumulation_steps=1, tol=1e-4, n_iter_no_change=0, param_groups=None, no_decay=None)`, with
  a loss of `mojolearn.nn` (`nn.MSELoss()`, `nn.CrossEntropyLoss(weight=..., ignore_index=-100)`, `nn.HuberLoss(delta=
  1.0)`, ... 18 classes with PyTorch's names, arguments and defaults; `reduction='none'`, `label_smoothing` and
  `log_target=True` are refused in words; PyTorch's deprecated `size_average` / `reduce` are read as PyTorch reads
  them), an optimizer made without parameters (`optim.AdamW(lr=1e-3)`: PyTorch's optimizers take the parameters
  first; here the model supplies its own; the optimizer is read for its settings and never stepped by `fit`) and a
  learning-rate schedule made over that optimizer (`StepLR`,
  `MultiStepLR`, `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`, `ReduceLROnPlateau`, `LinearLR`, `PolynomialLR`,
  `CyclicLR`, `OneCycleLR`, `WarmupLinearLR`, `WarmupCosineLR`; the schedules and `RAdam` and `Adadelta` are new
  classes). The loss, optimizer and schedule names and the ~70 flattened options are removed (no alias). Each
  object's settings are read once, at `configure`; the training step is unchanged. Bits unchanged for the same
  settings. A recipe file's `"compile"` options are now a `"configure"` object of `[class, {arguments}]` entries.
- An optimizer made without parameters (`SGD(lr=0.1)`) is constructed (it was refused); its first step refuses in the
  words the empty parameter list was refused in.
- **The optimizers follow PyTorch's signatures** (torch 2.11's sources read): every optimizer takes PyTorch's
  arguments in PyTorch's order with PyTorch's defaults, Mojolearn's own (`accumulation_steps`,
  `resident`, `numeric_mode`, `device`, `module`) keyword-only and last. `Adam(amsgrad=False)` is the sixth
  positional and `Adam(decoupled_weight_decay=True)` steps AdamW's rule; `RMSprop`, `Adagrad`, `Adamax` and `NAdam`
  take `maximize`; `foreach`, `fused` and `capturable` are taken by name where PyTorch's class has them, at their
  defaults only (`foreach=None`, `fused=None`, `capturable=False`; any other value is refused in words: they choose
  PyTorch's implementation, and this library's one step body chooses its own launches), and
  `differentiable=True` is refused in corrected words. Every optimizer has `zero_grad(grads, set_to_none=True)`,
  `step(..., closure=None)` (a closure refused), `param_groups()`, and `state_dict()` / `load_state_dict(state_dict)`
  in PyTorch's layout (`{'state': {i: ...}, 'param_groups': [...]}`, PyTorch's buffer names, each buffer of its
  parameter's shape). `mojolearn.optim` holds the optimizers and `mojolearn.optim.lr_scheduler` the schedules.
- **Parameter groups for every optimizer, as PyTorch's**: `SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Lion`,
  `Adafactor`, `LAMB`, `Adamax` and `NAdam` take PyTorch's groups (in Python `params=[{'params': [...], 'lr': ...},
  ...]`; in every language `groups=[ParamGroup(params=n, ...), ...]` with the arrays, or `module=`'s tensors, in group
  order), each group stepped with its own options (`lr`, `weight_decay`, `momentum` / `betas`, `eps`, `maximize` and
  the class's own; the rest the optimizer's), one launch of the same step per group. `add_param_group(param_group)` is
  PyTorch's (the new group fresh, every other group's state kept), `set_group_option(group, name, value)` is
  PyTorch's `param_groups[group][name] = value`, a parameter in two groups is refused in PyTorch's words, and
  `state_dict()` / `load_state_dict()` carry every group in PyTorch's layout. PyTorch's list of dicts given as
  `params` did not reach the optimizer's groups before, and the sequence optimizers refused groups. One group (a flat
  parameter list) is stepped exactly as before: the same state, the same launches, the same bits. `ParamGroup` also
  takes `maximize`, `momentum_decay`, `decoupled_weight_decay`, `beta2_decay` and `d`; an optimizer made with groups
  is refused by `Sequential.configure` (give `configure(param_groups=...)`).
- `maximize=True` on `RMSprop`, `Adagrad`, `Adamax` and `NAdam` negates the gradient inside the step's kernel on every
  device (no copy of the gradients per step); a minimizing step runs the same kernel as before. Bits unchanged.
- `load_state_dict` of `RMSprop`, `Adagrad`, `Lion`, `Adamax`, `NAdam`, `Adafactor` and `LAMB` takes the saved
  options, as PyTorch's does (a saved option that differed was refused); an `RMSprop` state whose `momentum` is on
  where the optimizer's is off (or the other way) or whose `centered` differs is refused: it holds other buffers.
- **Schedules**: `ConstantLR` is PyTorch's (the rate times `factor` for `total_iters` epochs, for
  `Sequential.configure`); the warmup schedule that held the name is `ConstantWithWarmupLR` (Hugging Face's
  constant_with_warmup), without the `total_steps` and `min_lr` it accepted and did not use. `OneCycleLR` takes
  PyTorch's arguments (`total_steps` or `epochs` and `steps_per_epoch`, `cycle_momentum`, `base_momentum`,
  `max_momentum`, `last_epoch`) and `three_phase=True` gives PyTorch's three-phase rates (it answered the two-phase
  ones); the momentum is not cycled in a fit, so `cycle_momentum=True`, PyTorch's default, is refused where the
  schedule drives `configure`'s or a recurrent estimator's training.
- **The schedules take their optimizer, as PyTorch's**: `scheduler = StepLR(optimizer, step_size, gamma=0.1)`, then
  `optimizer.step(...); scheduler.step()`. Every schedule takes the optimizer first and holds it (a schedule whose
  optimizer was freed refuses at its step); construction sets the first rate and `step()` the next, written into each
  parameter group's `lr` from the schedule's closed form, with each group's own base rate (`initial_lr`, as
  PyTorch's); `get_last_lr()`, `last_epoch`, `base_lrs` and `state_dict()` / `load_state_dict()` as PyTorch's.
  `ReduceLROnPlateau.step(metrics)` takes `mode`, `factor`, `patience`, `threshold`, `threshold_mode`, `cooldown`,
  `min_lr` and `eps`; `SequentialLR(optimizer, schedulers, milestones)` and `ChainedScheduler(schedulers)` are new.
  `OneCycleLR` and `CyclicLR` with `cycle_momentum=True` cycle SGD's and `RMSprop`'s `momentum` and `Adam`'s and
  `AdamW`'s `betas[0]`; it is refused, as PyTorch's, for an optimizer without momentum (`Adagrad`, `Adadelta`,
  `Adafactor`), and for `Adamax`, `NAdam`, `LAMB`, `Lion` and `RAdam`, whose kernels carry their momentum's powers.
  `LambdaLR` and `MultiplicativeLR` are refused in words (they take a Python function). `step()` of `StepLR`,
  `MultiStepLR`, `ExponentialLR`, `ConstantLR`, `LinearLR` and `PolynomialLR` is PyTorch's recursive form over each
  group's current `lr`, in float64 (a rate set between steps is carried on, as PyTorch's); their `step(epoch)`,
  `lr_at`, `lr_values` and every other kind's rates are the closed form the fit evaluates (float32; the other kinds'
  PyTorch `get_lr` is itself closed, except `CosineAnnealingLR`'s, whose float64 cosine the core does not have in a
  form every host computes alike). Removed (no alias): the optimizers'
  `lr_schedule` option and attribute, the schedules' own `base_lr` / `peak_lr`, `device`, `config()` and
  `from_config`. Bits change for `StepLR` and `ExponentialLR` rates past the first step, `OneCycleLR` where `max_lr`
  is not a float32, and `WarmupCosineLR` where `min_lr` is not one.
- **`CosineAnnealingLR` takes a fractional `T_max`**, `MultiStepLR` any number of milestones in any order (a repeated one
  multiplies by `gamma` again; a fractional or negative one equals no epoch and never fires) and
  `MultiMarginLoss` `p=2.0`, as PyTorch's.
- **Mojo: `function_call` answers a function with an optional output array when none is given** (`ndimage.zoom` and the
  other `ndimage` functions with `output=`, the `special` functions with `out=`); a given one needs
  `function_call_in_place`.
- **A `Sequential` without parameters runs `forward`**, as PyTorch's `nn.Sequential(nn.ReLU())` does: activations, pools,
  padding and shape layers alone, in float32, float64 and float16, sized by each input. `state_dict()` has no entries;
  `configure` and `fit` refuse such a model in words (there is nothing to train).
- `AdaptiveAvgPool1d` in a `Sequential` takes any output size, by PyTorch's windows; a size that did not divide the length
  was refused.
- **`Sequential.train(mode=True)` and `eval()`**, PyTorch's module mode: `forward` runs in training mode (the default,
  as before) or, after `eval()`, as `predict` does, a float64 or float16 model's too; `fit`, `train_step` and `predict` are unchanged by the mode.
- **`Sequential.state_dict()` in PyTorch's keys, order and shapes**: one index per module as it was added (a stacked
  or bidirectional LSTM, a transformer layer and a container are one module), `weight_ih_l0` ... `bias_hh_l1_reverse`,
  a batch norm's `num_batches_tracked` (int64, the training batches whose forward updated the running statistics), a
  `MultiheadAttention`'s `in_proj_weight`, `in_proj_bias`, `out_proj.weight`, `out_proj.bias` in PyTorch's order (no
  biases without bias; `q_proj_weight`, `k_proj_weight`, `v_proj_weight` when `kdim` differs), a transformer layer's
  `self_attn.*`, `linear1.*`, `norm1.*`, a transformer stack's `layers.<j>.*`; `Sequential.attention`'s projections
  under Hugging Face's names (`q_proj.weight` ... `o_proj.weight`). Before a fit it answers the parameters a fit with
  seed 0 starts from when the input size is known. `parameters()` / `named_parameters()` yield parameters only.
  `load_state_dict(state_dict, strict=True, assign=False)` as PyTorch: returns `(missing_keys, unexpected_keys)`,
  refuses in PyTorch's words (missing and unexpected keys, size mismatches, every tensor checked before any is
  copied), keeps the model's values of the keys a `strict=False` mapping lacks; `assign=True` raises. A Sequential
  checkpoint's tensors carry the `state_dict()` keys. The Sequential member store is `MojolearnSequentialMemberStoreV8`.
  Then (audit w677a): `num_batches_tracked` counts every training forward as PyTorch does, `loss_and_grads` included
  (`apply_gradients` runs none); a safetensors file's `num_batches_tracked` is read; a count of another shape is a
  size mismatch with the others. The Sequential checkpoint record is version 6: it stores each layer record's
  module index and `num_batches_tracked`, so a loaded model keeps its keys and counts (the indices of records
  without tensors were guessed before); a version 5 file is refused by name ("save the model again"). An optimizer
  given `model.parameters()` steps the tensors `parameters()` yields, in its order: it no longer steps a batch
  norm's running statistics (a weight decay moved them) and a parameter group's tensor count is PyTorch's.
- **`Sequential.predict_proba` in float64 and float16.** A model converted with `.to(dtype=...)` and fitted with
  `NLLLoss` or `BCEWithLogitsLoss` answers its class probabilities in its own dtype, as a float32 model does.
- **A refused `Sequential.fit` leaves the model as it was**: its parameters, optimizer state and predictions are those
  from before the call, whatever argument was refused. A model whose layers were changed after its parameters were set
  says so when it is used, until it is given parameters for all its layers.
- **One `save` / `load` pair.** `Sequential.save(path, *, optimizer=True)` writes the model file and its
  `.verify.json`: with `optimizer=True` the whole training state (`Sequential.load(path).fit(X, y, resume=True)`
  continues exactly), with `optimizer=False` the inference model. It replaces `save_checkpoint(path)` and
  `export(path)`; `Sequential.load(path)` replaces `Sequential.from_checkpoint(path)` (the same loader). On
  `LanguageModelTrainer`, `save(path)` replaces `export_checkpoint(path)` and `save_checkpoint(path)`, and
  `LanguageModelTrainer.load(path, ...)` replaces `from_checkpoint`. A call of a removed name is refused in words
  naming the new one ("... has no attribute 'export': it was removed; use save(path, optimizer=False)").
- **One `upsample`**, as PyTorch's one `nn.Upsample`: `Sequential.upsample3d` is removed and `upsample` upsamples
  one, two or three spatial axes. The axes are those the call states (a `size` or `scale_factor` tuple's length,
  `scale_factor=(2, 2, 2)` included; mode `'linear'`, `'bilinear'` or `'trilinear'`; the keyword-only `dims`), or,
  for a number with `'nearest'`, the model's input when the layer is added (an `input_shape` of four axes is a
  volume). The layers and their kernels are the ones the two names built.
- **Mojo: a model's file bytes are `save_bytes()`**, as in Python: the method every model-file struct had as
  `save()` is now `save_bytes()` (`load(bytes)` reads them back), so `Sequential.save(path=..., optimizer=...)` and
  `LanguageModelTrainer.save(path=...)` are each struct's one `save`.
- **`ops.Tensor`**: in Python a session's tensors are PyTorch-like objects: `(x @ w + b).relu().mean().backward()`,
  `x.shape`, `w.grad`, `x.numpy()`, `x.item()`, `x[0]`, `x[:, 1:3]`; each operator and method is one call of the
  session's method of that name (a Python number in an operator is the session's `full` first). A tensor is still
  the session's integer handle, so every session method takes it; `==` compares handles (use `x.eq(y)`).
- **Go: a program's `Run` returns its outputs.** `Session.Run`, `Program.Run`, `Program.RunIf`,
  `ImportedProgram.Run`, `ImportedProgram.RunTorch` and `ImportedProgram.RunIf` return an `Output` whose `Items` are
  the program's outputs in order (they returned an `Array` that was always nil).
- **Mojo: an array of any rank for a method.** `MemberMatrix(...).with_shape(extents)` gives a method an array of
  rank 3 to 8, such as the `(1, 1, 28, 28)` input of an imported model's `run`.

### Single-cell front-ends

- **`adapters.single_cell.run(function, arguments, container)`**: one Scanpy or Squidpy step (`pp.normalize_total`,
  `pp.pca`, `pp.neighbors`, `tl.leiden`, `tl.umap`, `gr.spatial_neighbors`, ...) run on a `SingleCellData` by the
  core in every language, its results written into the container under Scanpy's keys (`obsm['X_pca']`,
  `obsp['connectivities']`, `obs['leiden']`, `uns['neighbors']`, ...), what it wrote answered. A C++, Rust, Go,
  Julia, MATLAB, Mojo or Lean program runs the AnnData workflow with no Python. The Python AnnData / MuData and the R
  SingleCellExperiment front-ends now ask `single_cell_plan` which elements the step reads (its new `reads`), lend
  just those onto a container without copying them, call `run` with their object's description (`contents=`) and
  package back what it wrote: the two plan interpreters they held are gone, so the two languages give the same
  answers (a missing category code is refused in both; covariates are stacked once by the core in both).
  `var['highly_variable']` is written as a bool column by the core. The step's inputs are read where the container
  holds them (no copy of X); its outputs are moved into it. `tl.scvi` (scvi-tools' `SCVI` setup, train and latent
  representation, `obsm['X_scVI']`) is offered. `SingleCellData.set` takes a one-dimensional `data` with
  `shape=(rows, columns)` as that C-order matrix, read in place. `write_h5ad` writes nothing for a `None` in uns, as
  anndata does.
- **`write_h5ad`** (`adapters.h5ad.write_h5ad(filepath, adata, ...)`, anndata's `anndata.io.write_h5ad`) writes a
  `SingleCellData` container as an AnnData `.h5ad` file in every language, with no Python and no HDF5 library: X
  dense or CSR / CSC, obs and var (categorical, numeric, bool, string and nullable columns), obsm, varm, obsp, varp,
  layers, uns (nested) and raw, each in AnnData's own encoding, so AnnData, Scanpy and `read_h5ad` read the file
  back. `compression='gzip'` (with `compression_opts`, h5py's levels), `as_dense` and
  `convert_strings_to_categoricals` (AnnData's default, True) are AnnData's, and `compression='lzf'` is h5py's; its older
  spellings `compression=4` / `compression=True` are refused (write `compression='gzip', compression_opts=4`).
  As AnnData does, obs and var are always written (a container with no index set gets AnnData's default names
  `'0'`, `'1'`, ...), and X or a layer of more than two dimensions, a key with a `/` outside uns and a column named
  `_index` are refused in AnnData's words. The container's arrays are written from its own buffers, never copied,
  and without compression the same container gives the same file bytes on every platform (with gzip the data read
  back are the same; the compressed bytes are the system zlib's).
- **`adapters.single_cell.name_positions`** takes a boolean `mask` (NumPy bool, R logical, Julia `Bool`) as well as
  uint8 0 / 1; an R logical mask holding NA is refused (it was read as 0 with a warning).
- **`gr.spatial_autocorr`** on a SingleCellExperiment and on AnnData: the frame's columns are named by the core, in
  the same order in every language.
- **SingleCellExperiment front-end**: an optional statistic the fit did not make (for example
  `highly_variable_nbatches` without batches) is no longer written into `rowData` as an empty column; nothing is
  written, as the AnnData front-end does.
- **SingleCellExperiment front-end**: a sparse result written to an assay stays sparse (it was stored dense), as the
  AnnData front-end keeps a sparse `X`.
- **Docs**: an imported program's run on CUDA or ROCm tensors and MAX GPU buffers stays on the GPU and copies each
  input and output once there (it was described as copy-free); PyTorch models are run by exporting them to ONNX and
  importing the file; an Apple MPS tensor is refused in words naming `.cpu()` (it was described as staged through
  the host).
- **`SingleCellData`**, a native AnnData-compatible container in every language (C, C++, Rust, Go, Julia, MATLAB, R,
  Mojo, Lean, Python): X, obs, var, obsm, varm, obsp, varp, layers, uns and raw, dense and CSR / CSC matrices,
  categorical, nullable and text columns. `set(slot, key, data, ...)` (the key in every call, as AnnData indexes a
  slot: `set("obsm", "X_pca", a)` for `adata.obsm["X_pca"] = a`, `set("X", "", x)` for `adata.X = x`; Python
  offers it too) stores a copy of your arrays, or with
  `copy=False` borrows them without one; `get(slot, key)` reads an element back; `keys(slot)` lists a slot; `describe()` gives
  what the single-cell planner reads.
- **`adapters.h5ad.read_h5ad` returns a `SingleCellData`** (it returned the file's elements as fields named by their
  paths): read an element with `get`, for example `get("obsm", "X_pca")`. Bool columns stay bool. Every number keeps
  the width the file stores, as AnnData's own reader does: a sparse matrix's `indices` and `indptr` come back int32 or
  int64 as written (they were always int64; another writer's int16 or uint32 indices become the smallest of int32 /
  int64 that holds them), a categorical's codes in their stored signed width (they were int64), and int8, int16,
  uint16, uint64 and float16 arrays as themselves (they were int32, int32, int32, int64 and float32), so
  `write_h5ad` then `read_h5ad` gives back the same dtypes. An index, pointer or codes dataset stored as uint64 that
  holds a value above 2^63 - 1 is refused with a message naming it. A sparse matrix's values of any of these widths
  (float16, int8, int16, uint8, uint16, uint32, uint64 or bool, besides float32, float64, int32 and int64) are taken
  wherever a sparse X is, from every language, cast once to float32.
- **AnnData**: `mojolearn.adapters.anndata.read_h5ad(filename)` reads an .h5ad file into an `anndata.AnnData` with
  Mojolearn's own reader; `as_single_cell_data(adata)` and `as_anndata(data)` convert between the two without copying
  X. **SingleCellExperiment**: `sce_as_single_cell_data(x)` and `sce_from_single_cell_data(scd)`.
- **Lists of text cross the C interface as one block.** Every language sends a list of strings (an index's names,
  category names, a categories list, text classes, feature names) as one buffer of the strings' bytes and one array
  of offsets, the layout an Arrow string array uses (C: `MOJOLEARN_VALUE_TEXT_COLUMN`; the C interface version is
  16). `name_positions`, `category_codes` and `intersect_names` read the names where they lie, with no object made
  per name, and take a name holding a NUL character in every language; any other parameter that takes a list of
  strings refuses a string holding a NUL, naming it (it was sent as a nested value before, or refused). Python sends a NumPy string array
  without making a Python string per value, and a pyarrow string array (or a pandas column backed by one) without a
  copy; the AnnData and MuData front-ends lend their names the same way. A list whose bytes are not valid UTF-8 is
  refused with a message naming the value.
- **A column of strings is set into a `SingleCellData` as a list.** `set("obs", "cell_type", ["a", "bb", "", "ccc"])`
  takes each language's own list of strings as `data` (and a categorical's `categories` as a list), and `get` gives
  it back as that language's list of strings. The container keeps its own copy of a list (also with `copy=False`),
  in the form `read_h5ad` keeps a file's string column in, so `write_h5ad` writes both alike. Rust passes a
  `PackedText` where an array goes. `digest` takes a list of strings, and in Python a NumPy string array too. A list
  of strings is one axis of values in every language: a two-dimensional array of strings (Python) or cell matrix of
  texts (MATLAB), a character matrix (R) or a matrix of strings (Julia) given where a list goes is refused with a
  message naming the argument (it was read as fewer values, or flattened), and an `(n, 1)` column goes as its `n`
  values in Python, R, Julia and MATLAB alike. In R a length-one character vector is one string, as R holds it;
  `digest(as.array("a"))` or `digest(list("a"))` hashes the list of one string, as `digest(["a"])` does elsewhere.
  An empty list of strings or an empty array is sent as given and empty in every language (Mojo and Go's
  `SetAttribute` sent it as missing).
- **`SingleCellData.set` checks a text column once.** A text column given as its bytes (with `offsets`, or each value
  NUL-ended) is now refused when its bytes are not valid UTF-8 or its offsets decrease, as a list of strings is; it
  was kept and answered as given.

### Packages

- **macOS 15.** The Mac package (CPU and Metal) runs on macOS 15 and newer on Apple silicon.
- **The CPU library where Metal cannot run.** On a macOS older than the Metal library's minimum, or when Metal cannot
  run a small kernel and give its answer, every language uses the CPU library and says so once with the macOS found,
  the minimum and the reason: a Python, Julia or MATLAB warning, an R startup message, else standard error. A Metal
  library named in `MOJOLEARN_LIB_NAME` that cannot run is an error there. A Rust, Go, C++, C or Mojo program linked
  with the Metal library asks again where it runs and uses the CPU library beside it on a Mac that cannot run Metal.
- **R installs the newest library by itself.** `install_mojolearn()` reads the releases' own list of archives and
  installs the newest library the R package works with, checking each download against that list; `version =`
  names a release and `sha256 =` pins one archive. The R package changes only when its own interface does.
- **Package descriptions** read the same in every language's index.
- **Smaller GPU wheels.** Every GPU library, `identical` and `fast`, ships compressed in one archive per vendor, and
  only the files of the library chosen for your GPU are unpacked, the first time it is loaded or ahead of time with
  `mojolearn unpack` ([Install](docs-site/install.md#the-gpu-libraries)). `mojolearn unpack` replaces
  `mojolearn unpack-fast`, and `MOJOLEARN_UNPACK_DIR` replaces `MOJOLEARN_FAST_DIR`.

### Verify

- **The multi-device drivers are part of verify.** Every driver that trains or predicts across devices is run with
  two ranks on one GPU and must give the one-device bits, on each vendor.
- **Three pretrained networks in verify.** `python -m mojolearn verify` imports and runs MNIST-12, MobileNet V3 Small
  (torchvision's `IMAGENET1K_V1` weights) and BERT-Tiny (`google/bert_uncased_L-2_H-128_A-2`) from ONNX files that
  ship with the package, each with its licence notice, on fixed inputs and offline: the outputs must give the recorded
  digest on every vendor, the leading outputs of MobileNet V3 Small and BERT-Tiny must match ONNX Runtime's, and each
  file's SHA-256 is checked against the model catalog before it is imported. `verify --quick` runs MNIST-12. The
  files sit in the `models` directory beside the library (`MOJOLEARN_MODELS_DIR` names another); MNIST-12 is read
  from there too instead of from a copy inside the library. The files ship once: in the `mojolearn-core` wheel on
  Linux and the `mojolearn` wheel on macOS (each about 28 MB larger), in the core native archive and the MATLAB
  toolbox; the GPU wheels, the other language packages and the Homebrew formula carry no copy of their own.
- **ONNX import:** `CastLike`, and `Cast` of integer values to bool (the cast an attention mask takes);
  `GatherElements` (any rank and axis, int32 or int64 indices, negative indices counting from the end); constant
  `GatherND` indices out of range are refused when the model is imported, as `Gather`'s are.
- **Release checks** use one real pretrained network and one real tokenizer file beside tree-model import and the
  byte language model.
- **The verify functions are one module.** `verify_lanes`, `verify_compare`, `verify_model`, `verify_recipe` and the
  other `verify_*` functions are now `verification.lanes`, `verification.compare`, `verification.model`,
  `verification.recipe` and so on, in every language (`verification$lanes` in R, `Verification.lanes` in Julia);
  `verify()` stays at the top level and `python -m mojolearn verify` and every `verify-...` command are unchanged.
  `activity_begin`, `activity_end` and `mode_policy_mask` are now in the module `diagnostics`. The old names are gone.

### Distances

- **Pairwise distances as functions.** `spatial.distance.cdist`, `pdist` and `squareform` with SciPy's names, metrics,
  aliases and arguments (`p`, `w`, `V`, `VI`, `out`), and scikit-learn's `metrics.pairwise_distances`,
  `euclidean_distances`, `nan_euclidean_distances`, `pairwise_distances_argmin`, `pairwise_distances_argmin_min`,
  `pairwise_distances_chunked` and `metrics.pairwise.manhattan_distances`, `cosine_distances` and
  `haversine_distances`, on the CPU and every GPU, with the same bits on each
  ([Distances](docs-site/user_guide/distances.md)). `pairwise_distances_chunked` returns its blocks together,
  so a matrix larger than `working_memory` is refused; `pairwise_distances_argmin(_min)` take the metric's arrays
  `w`, `V` and `VI` as keyword arguments.
- **One distance computation everywhere.** These functions, the neighbors searches, KDE, OPTICS, MeanShift, Affinity
  Propagation, FlowSOM, Isomap, MDS, KNNImputer, the spatial statistics, the covariance Mahalanobis distances, the
  approximate neighbors (IVF, CAGRA, t-SNE), UMAP, the ball cover, DBSCAN, the Gaussian mixture E-step and the
  silhouette and trustworthiness scores
  compute a distance with the same code. Results of OPTICS, MeanShift, Affinity Propagation, FlowSOM, Isomap and MDS
  with a Minkowski or cosine metric, and of the neighbors searches with the correlation metric, change in their last
  bits, on every device together.
- **Pairwise kernels and paired distances as functions.** scikit-learn's `metrics.pairwise_kernels` and
  `metrics.pairwise.linear_kernel`, `polynomial_kernel`, `sigmoid_kernel`, `rbf_kernel`, `laplacian_kernel`,
  `cosine_similarity`, `chi2_kernel`, `additive_chi2_kernel`, and `paired_distances`, `paired_euclidean_distances`,
  `paired_manhattan_distances`, `paired_cosine_distances`, with scikit-learn's names, defaults and arguments
  (`gamma`, `degree` as any real of at least 1, `coef0`, `filter_params`), on the CPU and every GPU, with the same
  bits on each ([Distances](docs-site/user_guide/distances.md)).
- **One kernel computation everywhere.** These functions and the kernel matrices of SVC, SVR, OneClassSVM,
  KernelRidge, Nystroem, KernelPCA, the sparse variational Gaussian process, the Gaussian processes' RBF kernel and
  the spectral embedding's RBF affinity compute each kernel with the same code. KernelRidge and Nystroem with the
  cosine kernel change in their last bits (the cosine is now the inner product over the two norms, as the cosine
  distances compute it, where the rows were normalized first), on every device together. SpectralClustering refuses a
  negative or NaN `gamma` in scikit-learn's words, as SpectralEmbedding already did.

### Special functions

- **`special`, a new module with scipy.special's names.** `erf`, `erfc`, `ndtr`, `ndtri`, `gammaln`, `digamma`
  (also `psi`), `expit`, `logit`, `log_expit`, `log1p`, `expm1`, `xlogy`, `xlog1py`, `entr`, `rel_entr`, `softplus`
  and `i0`, as ufuncs over arrays of any rank with NumPy's broadcasting and `out=`, float32 and float64, on the CPU
  and every GPU, the same bits on each. They are the functions the library's own algorithms compute, and those
  algorithms now share them: the t, F and chi-square tails, bioequivalence, npde's tests, the scorecard,
  Gaussian-process classification, BayesianGaussianMixture, KernelDensity's normalization, PCA's
  `n_components='mle'`, the Poisson GLMM's log-likelihood, QuantileTransformer's normal output, RobustScaler's
  `unit_variance`, the convergence diagnostics' rank normalization, Platt scaling, the survival models and the float64
  Sequential models' erfc, expm1 and log1p each ran their own copy of one of these functions before. Their results
  change in the last bits, on every device together; npde's t and chi-square tests no longer switch to a normal
  approximation above 100 degrees of freedom, and `gammaln` and `digamma` of a negative non-integer give SciPy's
  values where the float32 log-gamma gave NaN.
- **`special.zeta` and `special.polygamma`.** SciPy's `zeta(x, q=None, out=None)` (the Riemann zeta function, or the
  Hurwitz zeta function with `q`) and `polygamma(n, x)`, float32 and float64, on the CPU and every GPU, the same bits
  on each, with SciPy's limits (+inf at the poles, NaN for a fractional or negative order). They share one summation
  with the gradient of `digamma` in the autograd sessions, whose float32 trigamma now also has values below 0 (it
  gave NaN there) and changes in its last bits. The float32 `gammaln` and `digamma` between -1/2 and 0 now take the
  fraction of their reflection exactly and change there.
- **Sixty-six more functions of `special`**, with SciPy's names and arguments, on the CPU and every GPU, the same bits
  on each. The gamma family (`gamma`, `loggamma`, `rgamma`, `gammasgn`, `beta`, `betaln`, `poch`, `multigammaln`) and
  counting (`comb`, `perm`, `binom`, `factorial`, `factorial2`, `factorialk`); the error functions (`erfinv`,
  `erfcinv`, `erfcx`, `erfi`, `dawsn`, `wofz`, `voigt_profile`, `fresnel`); `kl_div`, `huber` and `pseudo_huber`;
  `cbrt`, `exp2`, `exp10`, `cosm1`, `powm1`, `exprel`, `sinc`, `agm`; angles in degrees (`sindg`, `cosdg`, `tandg`,
  `cotdg`, `radian`); `expi`, `exp1`, `expn`, `shichi`, `sici`, `spence`; and the Bessel functions of a real order
  (`jv`, `jn`, `yv`, `iv`, `kv`, the scaled `jve`, `yve`, `ive`, `kve`, and `j0`, `j1`, `y0`, `y1`, `yn`, `i0e`, `i1`,
  `i1e`, `k0`, `k1`, `kn`, `k0e`, `k1e`), at large orders and arguments too. `exact=True` of the counting functions
  returns int64, and `wofz`, `erfcx`, `erfi` and `dawsn` take complex arguments.
- **Ninety-eight more functions of `special`**, on the same terms: elliptic integrals and Jacobi's functions (`ellipk`
  to `ellipj`, Carlson's `elliprc` to `elliprj`); the orthogonal polynomials `eval_*` and the Gauss rules `roots_*`,
  each node found by itself; `hyp0f1`, `hyp1f1`, `hyp2f1`, `hyperu`; the associated Legendre functions and spherical
  harmonics (`lpmv`, `legendre_p`, `assoc_legendre_p`, `sph_legendre_p`, `sph_harm_y` and their `_all` forms); the Bessel
  functions' derivatives, the Hankel, spherical Bessel, Airy and Struve functions and the zeros; `bdtr`, `nbdtr`, `pdtr`
  and their complements and inverses, `kolmogorov`, `smirnov`, `owens_t`; `boxcox` and its kin, `lambertw` (complex, any
  branch), `wrightomega`, `zetac`, `bernoulli` and `euler`. The elliptic filter design runs on the same integrals, which
  changes its last bits.
- **Thirty-three more functions of `special`**: the Kelvin functions (`ber`, `bei`, `ker`, `kei`, their derivatives,
  `kelvin`); the integrals `itj0y0`, `it2j0y0`, `iti0k0`, `it2i0k0`, `itstruve0`, `it2struve0`, `itmodstruve0` and
  `besselpoly`; `lqn`; `jnjnp_zeros`; `stirling2`, with int64 `exact=True`; Mathieu's functions (`mathieu_a`, `mathieu_b`,
  `mathieu_cem`, `mathieu_sem`); the spheroidal wave functions of the first kind (`pro_cv`, `obl_cv`, `pro_ang1`,
  `obl_ang1`, `pro_rad1`, `obl_rad1`); the parabolic cylinder functions (`pbdv`, `pbvv`, `pbwa`). `sph_harm_y` answers its
  gradient and Hessian with `diff_n`. `hyp2f1` past its branch point answers the real part of the function.
  `roots_legendre`, `integrate.fixed_quad` and the Gauss grid of the spherical harmonic transforms take their nodes from
  one body, exact to the last places beside the ends of the interval, which changes their last bits.
- **Complex arguments of `special`**, where SciPy takes them: the gamma family (`gamma`, `rgamma`, `loggamma`,
  `digamma`), the error functions (`erf`, `erfc`, `ndtr`, `log_ndtr`, `fresnel`), `exp1`, `expi`, `shichi`, `sici`,
  `spence`, the Riemann `zeta`, `log1p`, `expm1`, `xlogy`, `xlog1py`, `wrightomega`, the Bessel and Hankel functions with
  their derivatives and scaled forms, the spherical Bessel functions, `airy`, `airye`, `hyp0f1`, `hyp1f1`, `hyp2f1`, the
  orthogonal polynomials, the Legendre functions (`legendre_p`, `assoc_legendre_p`, their `_all` forms, `lqn`) and Carlson's
  `elliprc`, `elliprd`, `elliprf`, `elliprg`, `elliprj`. `y0_zeros`, `y1_zeros` and `y1p_zeros` take `complex=True`. On a
  branch cut the sign of a zero imaginary part names the side, as in C.
- **`hyp1f1` at a negative `a` and an argument between 50 and some hundred** takes its asymptotic series only where the
  series reaches the last place.
- **Eighty-two more functions of `special`**: the modified Mathieu functions and the Fourier coefficients
  (`mathieu_modcem1` to `mathieu_modsem2`, `mathieu_even_coef`, `mathieu_odd_coef`); the spheroidal functions of the second
  kind, those of a given characteristic value and the characteristic values in sequence (`pro_rad2`, `pro_ang1_cv`,
  `pro_cv_seq` and their kin); `lqmn`; the ellipsoidal harmonics `ellip_harm`, `ellip_harm_2`, `ellip_normal`; `itairy`,
  `modfresnelp`, `modfresnelm`; the zeros of the Kelvin functions, of `erf` and of the Fresnel integrals; the rules
  `roots_chebyc`, `roots_chebys` and `roots_sh_*`; `assoc_laguerre`, `diric`, `lmbda`, `riccati_jn`, `riccati_yn`,
  `pbdv_seq`, `pbvv_seq`, `pbdn_seq`; `wright_bessel`, `log_wright_bessel`; the noncentral distribution functions
  (`chndtr`, `nctdtr`, `ncfdtr`), `tklmbda`, `ndtri_exp` and the inverses of the distribution functions in their parameters
  (`bdtrik`, `btdtria`, `gdtrix`, `nrdtrimn` and their kin).
- **`gammaln`, `digamma` and `gammaincc` keep their digits where their values are small:** `gammaln` beside 1 and 2,
  `digamma` beside its zeros 1.4616 and -0.5041, and `gammaincc` at a small shape and argument, whose value also changes
  in the last bits in the chi-square and gamma tails that call it.
- **The distribution tails.** `special.betainc`, `betaincc`, `betaincinv`, `betainccinv`, `gammainc`, `gammaincc`,
  `gammaincinv`, `gammainccinv`, `stdtr`, `stdtrit`, `chdtr`, `chdtrc`, `chdtri`, `fdtr`, `fdtrc`, `fdtri`, `gdtr`,
  `gdtrc` and `log_ndtr`, with SciPy's names and the same ufunc form, and the distribution methods `cdf`, `sf`,
  `ppf`, `isf`, `pdf` and `logpdf` of `stats.norm`, `stats.t`, `stats.chi2`, `stats.f`, `stats.beta` and
  `stats.gamma` with SciPy's arguments in SciPy's order, `loc` and `scale`
  ([Distribution functions](docs-site/user_guide/distributions.md)). They are the same code as every p-value the
  statistical tests, feature selection, the scorecard and the survival models report, so a test's p-value and the
  tail of its statistic agree to the last bit. The incomplete gamma uses Temme's uniform asymptotic expansion near
  its mean for shapes above 20, as SciPy does, so chi-square and gamma tails keep their digits at any number of
  degrees of freedom (`gammaincc(1e10, 1e10)` is right to the last digit); complements and upper inverses are computed
  directly instead of as one minus the other: p-values change in their last bits, on every device together, and
  small ones by more. A float32 call computes in float64 and rounds once.
- **One dtype rule and one `device` keyword for `special`.** Every `special` function combines dtypes as NumPy 2
  does: a Python number does not widen a float32 array (`special.stdtr(10, t32)` is float32). Every `special`
  function takes `device=`, as `linalg` and `fft` functions do.

### Statistics

- **The statistics functions are the module `stats`.** `mannwhitneyu`, `ranksums`, `wilcoxon`, `ttest_ind`,
  `ttest_rel`, `ttest_1samp`, `ttest_confidence_interval`, `false_discovery_control`, `multipletests`, `rankdata` and
  `ks_2samp` are now `stats.mannwhitneyu` and so on, as in `scipy.stats`, in every language. The top-level names are
  gone.
- **Quasi-random sequences in `stats.qmc`.** `Sobol` and `Halton` are `stats.qmc.Sobol` and `stats.qmc.Halton`, where
  SciPy keeps them; the submodule `randstreams` no longer exports them.
- **`rng` for `stats.qmc.Sobol` and `Halton`, as SciPy 1.18.** The scrambling's seed is `rng`; `seed` is still taken
  with the same meaning, as SciPy takes it, and giving both raises SciPy's `TypeError`. `rng=None` (the default) is
  seed 0, the same points on every run (SciPy scrambles anew each time); an unscrambled sequence reads no seed. `Sobol(d)` serves SciPy's 21,201 dimensions (it served 37). `Sobol(bits=)` takes 1 to 64 (it took 32 only); None is 30, SciPy's default: at
  most `2**bits` points are drawn and the next one raises SciPy's `ValueError`, and with up to 24 bits every
  coordinate is a multiple of `2**-bits`. The points stay float32. `random(n, *, workers=-1)` takes SciPy's `workers`:
  -1 (every core, what is always run) is the default here and the only count taken (SciPy's default is 1); a
  positive count raises `ValueError`.
- **`RandomStream` follows `numpy.random.Generator` further.** `RandomStream()` with no seed is seed 0
  (`numpy.random.default_rng()` takes a new seed each time).
  `permutation(x, axis=0)` takes an array and answers its copy shuffled along `axis`, in its own element type, with
  the integer form's permutation at the same place of the stream. `random`, `standard_normal`,
  `standard_exponential` and `standard_gamma` take `dtype` (float32, their default here; float64 raises `TypeError`)
  and `out` (only None: the draws are returned), and `standard_exponential` takes NumPy's `method`: 'inv', the
  inverse transform it draws, is its default here (NumPy's is 'zig'), and `method='zig'` raises `ValueError`.
- **Correlation.** `stats.pearsonr` (with its result's `confidence_interval`, also callable as
  `stats.pearsonr_confidence_interval`), `stats.spearmanr` and `stats.kendalltau` with SciPy's signatures, alternatives,
  NaN policies and broadcasting of `x` and `y`. Spearman's and Kendall's coefficients come from exact integer counts;
  Kendall's pairs are counted by sorting, in time proportional to n log n.
- **ANOVA and contingency tables.** `stats.f_oneway` (Welch's form with `equal_var=False`) and
  `stats.chi2_contingency` (tables of any number of dimensions, Yates' correction, the power-divergence family by
  `lambda_=`).
- **Summary statistics.** `stats.gmean`, `hmean`, `pmean`, `tmean`, `tvar`, `tstd`, `tsem`, `tmin`, `tmax`, `moment`,
  `skew`, `kurtosis`, `variation`, `gstd`, `kstat`, `kstatvar`, `mode`, `trim_mean`, `trimboth`, `trim1`,
  `median_abs_deviation`, `gzscore`, `zmap`, `circmean`, `circvar`, `circstd` and `directional_stats`, with SciPy's axes,
  NaN policies and `keepdims`; the sums are float64 on every device.
- **Location, scale and slope.** `stats.ttest_ind_from_stats`, `quantile_test`, `median_test`, `brunnermunzel`, `mood`,
  `ansari` (its exact null on the GPU too), `linregress`, `pointbiserialr`, `theilslopes` and `siegelslopes`.
- **Frequencies, p-values, entropies and distances.** `stats.chisquare`, `power_divergence`, `combine_pvalues` (all five
  methods), `entropy`, `differential_entropy` (four estimators), `wasserstein_distance`, `energy_distance`,
  `percentileofscore`, `tiecorrect`, `stats.contingency.expected_freq` and `stats.contingency.association`.
- **Rank association, goodness of fit and multiple comparisons.** `stats.page_trend_test`, `weightedtau`, `somersd`,
  `chatterjeexi`, `cramervonmises`, `cramervonmises_2samp`, `anderson_ksamp`, `epps_singleton_2samp`, `goodness_of_fit`
  (normal, exponential, uniform and Laplace), `tukey_hsd` and `dunnett`.
- **Bins and empirical distributions.** `stats.contingency.crosstab` and `margins`, `stats.scoreatpercentile`, `cumfreq`,
  `relfreq`, `ecdf`, `binned_statistic`, `binned_statistic_2d` and `binned_statistic_dd`; and
  `stats.wasserstein_distance_nd`, for up to 4,096 pairs of points.
- **Distributions of vectors and matrices.** `stats.multivariate_normal`, `multivariate_t`, `dirichlet`, `multinomial`,
  `dirichlet_multinomial`, `multivariate_hypergeom`, `matrix_normal`, `wishart`, `invwishart`, `ortho_group`,
  `special_ortho_group`, `unitary_group` and `random_correlation`, as functions of their parameters and with the parameters
  held; one seed gives the same draws on every device.
- **Directions.** `stats.vonmises_fisher` (`pdf`, `logpdf`, `rvs`, `entropy`, `fit`), in two dimensions or more.
- **Quasi-Monte Carlo.** `stats.qmc.LatinHypercube` (strength 1 and 2), `PoissonDisk`, `MultivariateNormalQMC`,
  `MultinomialQMC`, `scale`, `discrepancy`, `update_discrepancy` and `geometric_discrepancy`; `optimization='random-cd'` and
  `'lloyd'` for every engine.
- **Tests of several samples.** `stats.kruskal`, `stats.friedmanchisquare`, `stats.alexandergovern`, `stats.levene`,
  `stats.bartlett` and `stats.fligner`, with SciPy's axes, NaN policies and `keepdims`; the rank sums are exact
  integers.
- **Goodness of fit and normality.** `stats.ks_1samp` and `stats.kstest` against a distribution named by a string
  (a callable is refused: the library never calls back), `stats.shapiro`, `stats.normaltest`, `stats.jarque_bera` and
  `stats.anderson` (normal, exponential, logistic, Gumbel and three-parameter Weibull; the interpolated p-value SciPy
  moves to in 1.19, with the critical values beside it; a simulated null distribution is refused). `stats.ks_2samp` and
  `stats.kstest` with a second sample take samples of any rank, broadcast apart from `axis` as in SciPy, with `axis` an
  integer, a tuple or None, `nan_policy='omit'` and `keepdims`.
- **Exact tests.** `stats.fisher_exact` (a table that is not 2 x 2 by 9999 random tables of a fixed seed, or every table
  with a `PermutationMethod` that reaches all arrangements),
  `stats.barnard_exact`, `stats.boschloo_exact` (their maximum by a fixed grid and a fixed refinement, not SciPy's
  random search) and `stats.binomtest`, of numbers or arrays, with its result's `proportion_ci` (also
  `stats.binomtest_proportion_ci`).
- **Discrete distributions.** `pmf`, `logpmf`, `cdf`, `sf`, `ppf`, `mean`, `var`, `std` and `stats` of `stats.binom`,
  `bernoulli`, `poisson`, `geom`, `nbinom`, `hypergeom` and `randint`, as functions and on frozen objects.
- **Continuous distributions.** 36 more under SciPy's names: `expon`, `lognorm`, `uniform`, `weibull_min`,
  `weibull_max`, `cauchy`, `logistic`, `laplace`, `gumbel_r`, `gumbel_l`, `genextreme`, `pareto`, `genpareto`,
  `rayleigh`, `invgamma`, `invgauss`, `halfnorm`, `halfcauchy`, `truncnorm`, `triang`, `powerlaw`, `loggamma`, `fisk`,
  `maxwell`, `chi`, `exponweib`, `exponpow`, `gompertz`, `loglaplace`, `vonmises`, `nct`, `ncx2`, `ncf`, `skewnorm`,
  `johnsonsu` and `johnsonsb`, each with its densities, tails, quantiles, moments, entropy and draws, and by name in
  `stats.ks_1samp` and `stats.kstest`. `fit` of 29 continuous distributions estimates by maximum likelihood, with
  `floc`, `fscale`, `f0` and `f1`, and 18 of them by the method of moments (`method='MM'`). `nnlf` and `expect` (of x,
  its square or its logarithm, over an interval, with `conditional`) are there for all 42.
- **Describing data.** `stats.describe`, `stats.sem`, `stats.iqr` and `stats.zscore` along any axis (`sem`, `iqr`,
  `f_oneway` and `kendalltau` along a tuple of axes too), with SciPy's `ddof`, `bias`, `rng`, `scale`,
  `interpolation`, `keepdims` and NaN policies.
- Each runs on the same code the library's own models use (the feature-selection scores' ANOVA, Pearson and
  chi-square, the scalers' column statistics, `rankdata`, the quantile family), sums its data in float32 in one fixed
  order and gives the same bits on the CPU and every GPU; p-values are computed in float64. The feature-selection
  scores keep their bits.
- **`stats.bootstrap` and `stats.permutation_test`, with SciPy's signatures and defaults.** `resample.bootstrap` and
  `resample.permutation_test` are now `stats.bootstrap(data, statistic, *, ...)` and
  `stats.permutation_test(data, statistic, *, ...)`, as in `scipy.stats`, in every language; the `resample` names are
  gone. `data` is a sequence of samples, the statistic is the second argument and every other argument is keyword-only;
  the seed is `rng` (None is seed 0, the same resamples at every call; SciPy draws new ones). `STATISTICS`, `METHODS` and `ALTERNATIVES` moved
  to `stats` with them.
- **`bootstrap` gives SciPy's default interval.** The default `method` is `'BCa'` and the default `paired` is False, as
  SciPy's; until now a call with the defaults returned the percentile interval of a paired resample. BCa now serves
  every statistic (`quantile`, `trimmed_mean` and `pearson` gained their jackknife). Two paired samples are given as
  `data=(x, y), paired=True`. The result's `bootstrap_distribution` (was `distribution`) holds, first, the values of
  `bootstrap_result`, the previous result's distribution, as SciPy's; `n_resamples=0` then re-reads the interval with
  another `method` or `confidence_level`.
- **`permutation_test` is exact when it can be.** When the distinct rearrangements number at most `n_resamples`, every
  one is enumerated, in SciPy's order, and the p-value is the exact share; until now the null was always drawn at
  random, so small samples had another p-value than SciPy's.
- `axis` (0 or -1 for the 1-D samples), `batch`, `vectorized` and SciPy's legacy `random_state` are accepted by name.
  `batch` is SciPy's memory bound: a positive int bounds the resamples held at once (the answer, bits included, does not
  depend on it); `vectorized` takes True, False or None and changes nothing (the named statistics are always
  vectorized); `random_state` is the same seed as `rng`, and giving both is refused. `bootstrap_result` takes the
  previous result object, as SciPy's, or its `bootstrap_distribution`. Empty and one-observation samples are refused in
  SciPy's words, as ValueError.
- **Degenerate data gives SciPy's NaN in every mode.** A BCa interval that cannot be computed (every resample on one
  side of the estimate, a constant jackknife) and `'pearson'` over a constant column now answer NaN, as SciPy's (which
  also warns), in `identical` as in `fast`; until now an `identical` library refused them. The NaN is one fixed word, so
  the bits are the same on every vendor.
- BCa's jackknife of `quantile` and `trimmed_mean` no longer materialises the n leave-one-out samples (its memory is
  O(n) at every n, and the old `n * (n - 1)` limit is gone), and the sort path of those statistics runs in chunks, so
  the old `n_resamples * n` limit is gone too; only one resample of more than 2**22 values is refused.
- **`stats.rankdata` answers SciPy's dtype**: float64 ranks for float64, integer and bool input, exact at every length,
  and float32 ranks for float32 input (the float32 nearest the exact rank), as SciPy 1.18 (they were float32 for every
  input, exact only below 2**23 values). Every method computes twice the rank as an exact integer and halves it in the
  float64 word itself, so the bits are the same on the CPU and every GPU (bits change). The values are still compared
  as float32.
- **Frozen distributions.** `stats.norm(loc, scale)`, `stats.t(df, loc, scale)`, `stats.chi2(df, ...)`,
  `stats.f(dfn, dfd, ...)`, `stats.gamma(a, ...)` and `stats.beta(a, b, ...)` return SciPy's frozen object: it holds the
  arguments as given (`args`, `kwds`, `dist`, as SciPy's), a wrong argument name or count is refused when it is made,
  and its methods (`cdf`, `ppf`, `pdf`, `mean`, `interval`, `rvs` and the others below) call the function forms with them (the same
  call, so the same bits); `stats.norm.cdf(x, loc, scale)` stays. Every language has it in its own idiom: R
  `stats_norm$frozen(loc = 1)$cdf(x)`, Julia `StatsNorm.cdf(StatsNorm.Frozen(loc = 1.0), x)`, Go `StatsNorm(loc,
  scale).Cdf(x)`, Rust `norm::frozen().loc(&loc).cdf(&x).call()`, C++ `stats::norm::frozen(loc, scale).cdf(x)`, MATLAB
  `mojolearn.stats.norm.frozen(loc, scale).cdf(x)`, Lean `({ loc := some l } : Stats.Norm.Frozen).cdf x`, Mojo
  `StatsNormFrozen(loc=l^, scale=s^).cdf(x^)`.
- **The distributions' summaries and draws.** `mean`, `var`, `std`, `median`, `support`, `interval`, `stats`,
  `moment`, `entropy`, `expect` and `rvs` of `stats.norm`, `t`, `chi2`, `f`, `beta` and `gamma`, as SciPy's, as
  functions and as methods of the frozen objects, on the CPU and every GPU. The moments, the entropies and `expect`
  (of x itself; a function is refused, since the library never calls back) are closed forms; `rvs` inverts one
  52-bit uniform of the counter-based stream per draw, so a seed gives the same draws on every device
  (`random_state` takes an int, a `RandomStream` or None, which is the fixed seed 0; SciPy draws a new seed).
- **`stats.<dist>.logcdf` and `stats.<dist>.logsf`** for norm, t, chi2, f, gamma and beta, as SciPy forms them (the
  normal's through `log_ndtr`; the others the log of the small tail, or `log1p` of minus the other tail past the
  median), on the one tail body.
- **`stats.pearsonr` warns for a constant input**, SciPy's ConstantInputWarning (its text and its class: a
  RuntimeWarning subclass, SciPy's own class when `scipy.stats` is imported), once per call; the answer stays NaN.
- The docstrings of `ttest_ind`, `ttest_rel`, `ttest_1samp`, `ks_2samp`, `spearmanr` and `kendalltau` state that the
  samples are taken as float32.

### Linear algebra

- **`sparse.linalg`, a new module with scipy.sparse.linalg's names.** `cg`, `bicgstab`, `bicg`, `cgs`, `tfqmr`, `qmr`,
  `gmres`, `lgmres`, `gcrotmk`, `minres`, `lsqr` and `lsmr` solve systems and least-squares problems with a sparse (CSR,
  CSC or COO) or dense matrix; `eigsh`, `eigs` and `svds` find a few eigenvalues or singular values, with SciPy's
  `which`, `sigma`, `ncv`, `tol`, `maxiter` and `v0`. They return what SciPy returns. The preconditioner `M` is a sparse
  or dense matrix, or `preconditioner='jacobi'` names one, and without a `v0` the start vector is fixed, so a call gives
  the same answer every time. Results are float32 (complex64 for `eigs`), the same bits on the CPU and on
  every GPU.
- **Sparse direct solves.** `sparse.linalg.spsolve` solves a sparse system by a sparse LU factorization with partial
  pivoting (a dense or a sparse right side; the four `permc_spec` orderings); `splu`, `spilu` and `factorized` answer
  the factors (`L`, `U`, `perm_r`, `perm_c`, `shape`, `nnz`) and `splu_solve` solves with them, transposed too;
  `spsolve_triangular` solves a sparse triangle. The factorization and the solves run on the GPU or the CPU in float64
  arithmetic, with the same bits on both; the answers are float32 for float32 input, else float64. `spsolve` of a
  singular matrix warns and answers NaN and the factorizations raise RuntimeError, as SciPy's do. `spilu` takes every
  word of SuperLU's `drop_rule` and keeps its storage within `fill_factor`. The `L` and `U` of a factorization go to
  `splu_solve` and `spsolve_triangular` as they are.
- **Functions, norms and structure of sparse matrices.** `sparse.linalg.inv`, `expm` (sparse products throughout, no limit
  on the order), `matrix_power`, `norm` (`ord` 2 and -2 to float64's accuracy), `onenormest`, `is_sptriangular` and
  `spbandwidth` take SciPy's arguments; `expm_multiply` also takes a sparse `A`, any order and a matrix `B`.
- **Eigenvalues of general matrices, Schur and Hessenberg forms.** `linalg.eig` (right and left eigenvectors),
  `linalg.eigvals`, `linalg.schur` (the real and the complex form, and `sort` by the four named conditions) and
  `linalg.hessenberg` take SciPy's arguments and stacks of matrices. `eig` and `eigvals` also solve the generalized
  problem (`b`, which may be singular) by the QZ iteration. The eigenvalues are complex64, in the order of the Schur
  form's diagonal, and the eigenvectors are float32 when every eigenvalue is real; each vector's entry of largest
  magnitude is real and positive. The same bits come out on the CPU and on every GPU.
- **`linalg.to_mxfp8`, `from_mxfp8`, `to_mxfp4` and `from_mxfp4`** store float32 values as 8-bit or 4-bit
  floating-point elements with one power-of-two scale for every 32 of them (the MXFP8 and MXFP4 formats of the Open
  Compute Project's Microscaling Formats specification, version 1.0), and read them back. `to_mxfp8` takes `saturate`: a
  value past the largest element becomes that element, or, with `saturate=False`, a NaN or an infinity.
- **`linalg.matmul_fp8`, `to_fp8` and `from_fp8`.** `matmul_fp8` multiplies matrices held as 8-bit floating-point codes
  (`'e4m3'` or `'e5m2'` elements with one power-of-two scale for the whole array, which `to_fp8` packs and `from_fp8`
  unpacks), or one such matrix and a float32 one. The arithmetic is float32: each code becomes its exact float32 value
  as it is read, and in `identical` mode the product has exactly the bits of `linalg.matmul` on the unpacked operands,
  the same on the CPU and on every GPU. A packed matrix is multiplied from either side (`transpose_a`, `transpose_b`) from the same codes.
- **`linalg.quantize_int4`, `dequantize_int4` and `matmul_int4`.** A float32 matrix as signed 4-bit integers, two a byte,
  with one power-of-two exponent for each row, and the product `a @ b.T` of two such matrices, or of float32 matrices the
  call rounds. The sums are exact integers, so in `identical` mode the bits are the same on the CPU and on every GPU.
- **`linalg.matmul_mxfp8` and `linalg.matmul_mxfp4`.** The product `a @ b.T` of two matrices in the block-scaled formats that
  `to_mxfp8` and `to_mxfp4` pack, one scale for every 32 elements of a row, or of float32 matrices the call rounds. In
  `identical` mode it has exactly the bits of `linalg.matmul` on the unpacked matrices, the same on the CPU and on every GPU.
- **Stored integer codes are given by name.** `linalg.matmul_int8` takes the exponents of int8 codes as `exponents_a` and
  `exponents_b`, `matmul_int15` the low planes as `lo_a` and `lo_b` too, as `matmul_int4` does, in every language;
  `lowbit.materialize_one` takes them as `exponents`.
- **A row that holds a NaN stays NaN in int8 and int15.** `linalg.quantize_int8` and `quantize_int15` give such a row the
  exponent 2147483647, and `dequantize_int8`, `dequantize_int15` and the products read it as NaN, as the 4-bit integers' do.
  Before, the NaN became the code 0.
- **int15 holds very small rows.** `linalg.quantize_int15`, `dequantize_int15` and `matmul_int15` are exact for a row whose
  largest magnitude is below 2^-113 too, which came back as 0, and a product cell of 0 between two very large rows is 0, not NaN.
- **`linalg.matmul_bf16` takes the bfloat16 bits on either side**, with float32 numbers on the other, and a recorded `Session`
  gives the gradient in whichever operand is float32.
- **`linalg.to_fp16`, `from_fp16`, `to_fp4` and `from_fp4`.** An array in half precision or in 4-bit floating-point elements with
  one power-of-two scale, and the way back: the values `matmul_fp16` and `matmul_fp4` multiply.
- **`MLPRegressor` and `MLPClassifier` take `operand_format='int4'`.** Each layer's inputs, weights and gradient are rounded to
  integers from -7 to 7 with one power-of-two scale an array, and their products are added exactly; the stored weights stay
  float32 and are rounded again after every step. `solver='lbfgs'` refuses it, as it refuses `'fp8'` and `'fp4'`.
- **`MLPRegressor` and `MLPClassifier` take `operand_format='mxfp8'` and `'mxfp4'`.** The elements of `'fp8'` and `'fp4'` with a
  power-of-two scale for every 32 of them, the block-scaled formats of `linalg.to_mxfp8` and `to_mxfp4`: each layer multiplies
  its operands as `linalg.matmul_mxfp8` and `matmul_mxfp4` do. `solver='lbfgs'` refuses both.
- **A record of what each numerical format costs and saves**, `docs/tests/latest/format_record.md`: the error of packing and of a
  matrix product, the score of a small network trained in the format or with its weights held in it, and the bytes it takes.
- **The gradient of a prediction of a reduced-format perceptron.** In a `Session`, the gradient of `predict`, `predict_proba` and
  `predict_log_proba` of an MLP with a reduced `operand_format` with respect to `X` now uses the rounded weights and inputs that
  the prediction multiplied. It used the float32 weights before, so its values change.
- **`MLPRegressor` and `MLPClassifier` take `operand_format='fp8'`.** The matrix products of every layer then multiply
  8-bit floating-point values: a layer's inputs and weights rounded to `'e4m3'` codes, the gradient reaching it rounded
  to `'e5m2'` codes, each array with one power-of-two scale (the codes `linalg.to_fp8` gives). The sums, the stored
  weights, the intercepts, the activations, the loss and the optimizer stay float32, and the rounding is treated as the
  identity when differentiating. In `identical` mode an `'fp8'` fit gives the same weights, bit for bit, on the CPU and
  on every GPU. `'float32'`, the default, is the fit every model had before.
- **`operand_format` also takes `'bfloat16'`, `'float16'`, `'fp4'`, `'int8'` and `'int15'`.** Each rounds a layer's
  inputs, weights and gradient to that format and multiplies the rounded values: half precision, the upper 16 bits of
  a float32, 4-bit floating-point codes, or integers of 8 or 15 bits, with one power-of-two scale per array (none for
  `'bfloat16'`). The floating-point formats add float32 sums; the integer formats add exactly and convert once. The
  rounding and the sums are Mojolearn's own arithmetic on every device, with no vendor's reduced-precision matrix
  hardware, so in `identical` mode a fit gives the same weights, bit for bit, on the CPU and on every GPU. The stored
  weights, the loss and the optimizer stay float32.
- **`linalg.matmul_fp16`, `linalg.matmul_fp4` and `linalg.matmul_fp64`.** `matmul_fp16` and `matmul_fp4` round two
  float32 matrices to half precision or to 4-bit codes, one scale per array, and multiply them with float32 sums: the
  product a layer computes with `operand_format='float16'` or `'fp4'`. `matmul_fp64` multiplies two float64 matrices
  in double precision, one fused multiply-add a step in a fixed order, the same bits on the CPU and on every GPU: the
  product of a linear layer of a float64 `Sequential`.
- **`MLPRegressor` and `MLPClassifier` take `solver='lbfgs'`, `warm_start=True` and sample weights, and `MLPRegressor`
  takes `loss='poisson'`.** `'lbfgs'` minimizes the loss of all rows by limited-memory BFGS, on the GPU for a GPU model,
  and stops by `tol`, `max_iter` and `max_fun`. A warm fit starts from the fitted weights and continues `loss_curve_`,
  `t_` and the shuffled orders; with SGD, no momentum and a constant rate, two fits of k epochs give the weights of one
  fit of 2k, bit for bit. `fit` and `partial_fit` take `sample_weight`, and an early-stopping score is weighted by it.
  `loss='poisson'` fits counts and rates with an exponential output. Every one of them works with every
  `operand_format`, except that `'lbfgs'` refuses `'fp8'` and `'fp4'`, whose gradients are too coarse for it. `MLPClassifier.partial_fit` takes `sample_weight` before `classes`, as scikit-learn does.
- **`score` of every linear model and support vector machine takes `sample_weight`**, as scikit-learn's: the weighted
  accuracy of a classifier, the weighted R² of a regressor.
- **`inference='bootstrap'` for `DRLearner`, `SLearner`, `TLearner` and `XLearner`**, econml's: `n_bootstrap_samples` and
  `bootstrap_type` (`'pivot'`, `'percentile'`, `'normal'`) are options of `fit`, and `effect_interval` and `ate_interval`
  read the resampled fits. The resampling is seeded and draws inside each arm.
- **`Adam` and `AdamW` take `amsgrad=True` everywhere**: in an `identical` library and on the CPU too, over arrays or a
  bound `Sequential`, with `max_exp_avg_sq` in `state_dict`. Before, only a `fast` GPU library served it.
- **`Adafactor` takes parameters of any number of dimensions**, as PyTorch's: the last two are factored, those before them
  a batch of matrices. A `Sequential` with convolutions compiles with `optimizer='adafactor'`.
- **`clip_grad_norm_` takes any `norm_type`**: 1, infinity, minus infinity, 0 or any other number, as
  `torch.nn.utils.clip_grad_norm_`.
- **`cross_entropy(reduction='none', return_grad=True)`** returns each row's gradient of its own loss beside the losses.
- **`survival.add_covariate_to_timeline(overwrite=False)`** adds each column of `cv_values` to the column of `long_form`
  that has its name, as lifelines does: `cv_cols` gives that column's position, or -1 for a new covariate; without it the
  covariate columns are taken in their order.
- **`logistic_inference` takes a class-weighted or multinomial fit.** With more than two classes the results are those of
  statsmodels' `MNLogit`: a row for each regressor and a column for each class but the first. A `class_weight` weighs each
  record as statsmodels' `var_weights` does. `cov_type` and the l2 penalty work with both.
- **`DRLearner.fit` takes `sample_weight` and `groups`.** The weights enter every nuisance fit, the final fit and the
  ATE and ATT with their errors; with groups the cross-fitting folds are `StratifiedGroupKFold`'s, so no group is on
  both sides of a split. `inference='statsmodels'` names the normal-theory inference it always computes.
  `causal.compute_propensity_score(calibrate_p=True)` calibrates the scores by an isotonic regression.
- **`MLPClassifier` and `CNNClassifier` take a label indicator.** A `y` of shape (n_samples, n_labels) holding 0 and 1 fits one logistic
  output per label; `predict` returns such an indicator, `predict_proba` the probability of each label, and
  `MLPClassifier.score` the share of rows whose every label is right, as in scikit-learn. Every solver and
  `operand_format`, sample weights, early stopping and `partial_fit` of `MLPClassifier` work with it.
- **`operand_format='float64'`.** `MLPRegressor` and `MLPClassifier` compute the whole fit in double precision: the
  layer products (`linalg.matmul_fp64`'s), the activations, the loss, the gradients and the optimizer. `coefs_`,
  `intercepts_`, `loss_curve_`, predictions and probabilities are float64. The same bits come out on the CPU and on every
  GPU; an Apple GPU, which has no double precision, computes them in software and is slow.
- **`linalg.lu`, `linalg.null_space` and `linalg.orth`.** `lu` answers SciPy's `(p, l, u)` (`permute_l`, `p_indices`),
  for square and rectangular matrices; `null_space` and `orth` answer orthonormal bases from `linalg.svd`'s factor, with
  SciPy's `rcond`.
- **Functions of a matrix.** `linalg.sqrtm`, `logm`, `signm`, `fractional_matrix_power`, `cosm`, `sinm`, `tanm`,
  `coshm`, `sinhm`, `tanhm`, `expm_frechet` and `expm_cond` take SciPy's arguments and stacks of matrices; `funm` takes
  the function's name (`'exp'`, `'log'`, `'sqrt'`, `'sin'`, `'cos'`, `'sinh'`, `'cosh'` or `'tanh'`) and, with
  `disp=False`, answers SciPy's error estimate too; `expm_frechet` runs both of SciPy's methods. The results are
  float32, and complex64 where a negative eigenvalue makes a root, a logarithm or a power complex.
- **Matrix equations.** `linalg.solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov`,
  `solve_continuous_are` and `solve_discrete_are`, with SciPy's methods and arguments.
- **The generalized Schur form.** `linalg.qz` and `ordqz` (real and complex forms, the four named orders), `rsf2csf`
  and `cdf2rdf`.
- **More factorizations of `scipy.linalg`.** `linalg.ldl`, `rq`, `qr_multiply`, `cossin`, `pinvh`, `subspace_angles`,
  `clarkson_woodruff_transform`, and `qr_update`, `qr_insert` and `qr_delete`.
- **Banded, Toeplitz and circulant systems.** `linalg.solve_banded`, `solveh_banded`, `cholesky_banded`,
  `cho_solve_banded`, `eig_banded`, `eigvals_banded`, `solve_toeplitz`, `matmul_toeplitz` and `solve_circulant`.
- **Special matrices.** `linalg.toeplitz`, `circulant`, `hankel`, `companion`, `convolution_matrix`, `block_diag`,
  `diagsvd`, `dft`, `fiedler`, `fiedler_companion`, `hadamard`, `helmert`, `hilbert`, `invhilbert`, `leslie`, `pascal`,
  `invpascal`, `tri` and `khatri_rao`, and the tests `bandwidth`, `issymmetric` and `ishermitian`. All of these
  functions give the same bits on the CPU and on every GPU.
- **SciPy's triangular solve and Cholesky functions.** `linalg.solve_triangular`, `linalg.cholesky`,
  `linalg.cho_factor` and `linalg.cho_solve` take SciPy's arguments and give the same bits on the CPU and on every
  GPU; they run the `Cholesky` estimator's own factorization and solve.
- **`solve`, `lstsq`, `lu_factor` and `lu_solve` are in `linalg`.** They are now `linalg.solve`, `linalg.lstsq`,
  `linalg.lu_factor` and `linalg.lu_solve`, as NumPy and SciPy name them, in every language. The top-level names are
  gone.
- **One triangular substitution everywhere.** Every triangular solve in the library takes the same step, one fused
  multiply-add. The solves that rounded the product first (ridge, Bayesian ridge and quantile regression, the
  nonlinear mixed-effects models, Cox and AFT survival models, pharmacometrics and optimization) change in their last
  bits, on every device together.
- **Inverses, determinants, norms and more.** `linalg.inv`, `linalg.pinv`, `linalg.det`, `linalg.norm`,
  `linalg.polar` and `linalg.orthogonal_procrustes` take SciPy's arguments, and `linalg.slogdet` and `linalg.cond`
  NumPy's (SciPy has neither). They give the same bits on the CPU and on every GPU: `inv`, `det` and `slogdet` run
  `lu_factor`'s factorization and `solve`'s solve, `pinv`, `polar` and `orthogonal_procrustes` run `svd`'s
  factorization, and the norms take their sums in one fixed order. `inv`, `pinv`, `det`, `slogdet`, `cond`, `polar`
  and `orthogonal_procrustes` take stacks of matrices. `inv(a, assume_a='pos')` factors by Cholesky, as
  `cho_factor` does, and `cond` takes `inv`'s inverse.
- **One sign rule for `svd` and `qr`.** `svd` signs each column of U so that its largest entry is positive, with Vh's
  rows following; `qr` makes R's diagonal non-negative. The rule is the same on every route and every device, so
  some factors change sign.
- **`linalg` follows SciPy.** The functions of `linalg` take `scipy.linalg`'s arguments, defaults and return forms,
  as SciPy 1.18 gives them:
  - `qr(a, overwrite_a=False, lwork=None, mode='full', pivoting=False, check_finite=True)`: the default is SciPy's
    `'full'` (Q (M, M), R (M, N)); the modes are `'full'` (or `'qr'`), `'economic'`, `'r'` and `'raw'`; `'r'` returns
    the tuple `(R,)` with R (M, N), `'raw'` returns `((qr, tau), R)` with qr (M, N); the results are plain tuples.
    `pivoting=True` answers the permutation too, as SciPy does.
  - `svd(a, full_matrices=True, compute_uv=True, overwrite_a=False, check_finite=True, lapack_driver='gesdd', *,
    hermitian=False)` returns the tuple `(U, s, Vh)`; `'gesdd'` and `'gesvd'` name one method here. `svdvals(a, overwrite_a,
    check_finite)`, `lu_factor(a, overwrite_a, check_finite)`.
  - `lu_solve(lu_and_piv, b, trans=0, overwrite_b=False, check_finite=True)`: `trans` is the third positional
    argument.
  - `solve(a, b, lower=False, overwrite_a=False, overwrite_b=False, check_finite=True, assume_a=None,
    transposed=False)`: an exactly singular matrix raises `LinAlgError` ("A singular matrix detected: slice(s) [0]
    are singular."), where it returned non-finite values with a warning; `assume_a` reads only the part of a SciPy's
    solver for that structure reads (`'pos'` solves by Cholesky).
  - `lstsq(a, b, cond=None, overwrite_a=False, overwrite_b=False, check_finite=True, lapack_driver=None)`: `cond`
    for NumPy's `rcond`; its default cut is float32's epsilon times the largest singular value (it was that times
    max(M, N)); the residues of a matrix of rank below N are NaN.
  - `solve`, `lstsq`, `lu_factor`, `lu_solve`, `qr`, `svd` and `svdvals` take stacks of matrices (..., M, N) and
    answer an empty input as SciPy does (they refused both).
  - `expm` takes a matrix of any order (it refused above 17 x 17) and a stack of any rank. A matrix of order 64 or
    more is computed with its matrix products, norms and solve spread over every CPU core or the whole GPU (each
    such matrix ran in one thread before); its results change in the last bits, the same on every device.
  - `matmul` answers an inner extent of 0 with a product of zeros, and an empty product, as NumPy's (it refused).
  - `matmul` takes stacks of matrices as NumPy's does: `(..., m, k) @ (..., k, n)` with the leading axes broadcast
    (an extent 1 stretches), the product `(..., m, n)`; leading extents that do not broadcast are refused in NumPy's
    words. A 1-D operand is taken as NumPy takes it (the first as a row, the second as a column) and the added axis is
    removed from the product. A stack by one matrix is computed as one matrix product, and a stack of small products
    in one pass over the device (it was one launch per product). In `fast` mode on NVIDIA and
    AMD GPUs, float64 stacks, 1-D operands and zero extents give float64 products (they were refused).
  Results and their bits change wherever a default or a result changed, on every device together.
- **`LinAlgError` is SciPy's class in Python.** linalg's refusals raise `numpy.linalg.LinAlgError` (the class
  `scipy.linalg.LinAlgError` is, a ValueError; also `mojolearn.linalg.LinAlgError`), where they raised
  `MojolearnError`.
- **`expm_multiply` is in `sparse.linalg`.** `linalg.expm_multiply` is now `sparse.linalg.expm_multiply`, SciPy's
  place for it, in every language. The old name is gone.
- **One bfloat16 rounding; `linalg_fast` is gone.** Every conversion to bfloat16 rounds to nearest even with
  subnormal numbers kept, as PyTorch's `Tensor.to(torch.bfloat16)` (the identical build flushed them to zero first),
  so a bfloat16 subnormal converts back to itself; bits change for subnormal inputs only. A NaN converts to the one
  quiet bfloat16 NaN 0x7FC0 (PyTorch's CPU cast; it kept its sign), and autograd's bfloat16 autocast rounds with the
  same body. The module `linalg_fast` is
  removed: `linalg.to_bf16`, `from_bf16` and `matmul_bf16` run the fast Apple library's own bfloat16 kernels there,
  and `linalg_fast.has_bf16()` is `linalg.profile()`'s field `has_bf16`.
- **PLS's pseudo-inverse.** PLSRegression, PLSCanonical and CCA take `linalg.pinv`'s cutoff; their results are
  unchanged except where a cutoff falls among subnormal numbers.

### Optimization

- **`minimize` follows SciPy.** Its arguments come in SciPy's order (fun, x0, args, method, jac, hess, hessp,
  bounds, constraints, tol, callback, options); `method=None` picks SLSQP with constraints, L-BFGS-B with bounds and
  BFGS otherwise, as SciPy does.
  Bounds now hold for L-BFGS-B (the projected method of Byrd, Lu, Nocedal and Zhu) and for Nelder-Mead (SciPy's
  clip), and x0 is clipped into them. `options` takes SciPy's keys for each method, `maxfun` included and enforced;
  an unknown key is SciPy's `OptimizeWarning` instead of an error (`disp` too for L-BFGS-B, as SciPy 1.18's has
  none). Nelder-Mead takes `adaptive=True` (SciPy's dimension-adapted coefficients) and `return_all=False`.
  `hess`, `hessp` and `callback` are taken as None.
- **`minimize` has BFGS, CG, Newton-CG, Powell and TNC.** With SciPy's options, statuses and messages for each: BFGS
  answers `hess_inv`, Powell `direc`; Powell and TNC take bounds; `norm`, `c1` and `c2` are honoured. Newton-CG and TNC
  need no Hessian (its products come from the exact gradient). Many starts at once run on the GPU, as with the
  other methods. BFGS, CG and Newton-CG refuse bounds, where SciPy warns and ignores them. SciPy's options that are
  arrays are arguments of `minimize`: `hess_inv0` (BFGS), `direc` (Powell), `scale` and `offset` (TNC).
- **`minimize` has SciPy's trust-region methods**: `trust-constr` (linear constraints and bounds), `dogleg`,
  `trust-ncg`, `trust-krylov` and `trust-exact`, with SciPy's options, statuses and messages. The Hessian is the
  objective's own, exact; an `ops` program is differentiated twice. They run on the GPU as the other methods do.
- **`optimize.minimize_scalar`, `root_scalar`, `brentq`, `bisect` and `newton`**, SciPy's functions of one variable, over
  an `ops` program (`UserObjective`): Brent's, golden section and bounded minimization; `brentq`, `brenth`, `bisect`,
  `ridder`, `toms748`, `newton`, `halley` and `secant` roots, with `full_output`. `fprime=True` differentiates the
  program exactly, and `newton` solves from an array of starts on every core.
- **`optimize.least_squares` and `curve_fit`**, SciPy's nonlinear least squares, over an `ops` program that answers a
  vector: the reflective trust-region method with bounds and the robust losses (`soft_l1`, `huber`, `cauchy`, `arctan`),
  `dogbox`, and MINPACK's Levenberg-Marquardt. The Jacobian is the program's own, exact. `curve_fit` takes `sigma` as
  errors or as a covariance matrix, `nan_policy='omit'`, and any number of parameter tensors, and returns `popt` and
  `pcov`.
- **`optimize.nnls`**, SciPy's nonnegative least squares.
- **`optimize.root`, `fsolve` and `fixed_point`**, SciPy's roots of several functions, over an `ops` program that answers
  as many values as it takes: `hybr`, `lm`, `broyden1`, `broyden2`, `anderson`, `krylov`, `linearmixing`, `diagbroyden`,
  `excitingmixing` and `df-sane`. The Jacobian is the program's own, exact; many starts are solved at once. `krylov`
  takes SciPy's six inner solvers (`inner_method`, `lgmres` by default); the Jacobian approximations take SciPy's line
  searches, `wolfe` included, and `broyden1` and `broyden2` its three rank reductions.
- **SciPy's global searches: `optimize.differential_evolution`, `dual_annealing`, `basinhopping`, `shgo`, `direct` and
  `brute`.** `differential_evolution` evaluates a whole generation at once (`updating='deferred'`, the
  default; `'immediate'` is there too), with integral variables and a constraint program; `shgo` samples by Sobol or
  Halton points, or on a triangulation of the box. Without `rng` the seed is fixed, so every call and every device gives the same answer.
- **SciPy's older names**: `fmin`, `fmin_powell`, `fmin_bfgs`, `fmin_cg`, `fmin_ncg`, `fmin_l_bfgs_b`, `fmin_tnc`,
  `fmin_slsqp`, `fminbound`, `brent`, `golden`, `bracket`, `leastsq` and `line_search`, with SciPy's tuples.
- **`optimize.lsq_linear`** (`trf`, with `lsq_solver` `exact` or `lsmr`, and `bvls`), **`quadratic_assignment`** (`faq`
  and `2opt`), `approx_fprime`, `check_grad`, `rosen`, `rosen_der`, `rosen_hess` and `rosen_hess_prod`.
- **`minimize(method='SLSQP')` takes constraints that are programs**: `eq_constraint` (0 at the solution) and
  `ineq_constraint` (at least 0). `optimize.Bounds` and `optimize.LinearConstraint` return the arrays `bounds` and
  `constraints` take, their `keep_feasible` included, which `method='trust-constr'` holds at every iterate.
- `minimize` refuses a program whose output is a vector (it minimized the first value). A `UserObjective`'s program
  takes any number of inputs (it took four at most).
- **`integrate.solve_ivp`**, SciPy's initial value problems, over an `ops` program of the time, the state and `args`:
  the methods `RK45`, `RK23`, `DOP853`, `Radau` and `BDF` (their Jacobian the program's own, exact, or `jac`: another
  program or a constant matrix), `t_eval`, terminal and directed events, `first_step`, `max_step` and tolerances for
  each component. Many initial states run in one call, on the GPU one thread each, answered at `t_eval` or each at its
  own steps, and every state takes the same steps on every device.
- **SciPy's quadrature in `mojolearn.integrate`**, over an `ops` program, on the CPU or the GPU: `quad` (infinite ranges,
  break points, the weights `cos`, `sin`, `cauchy` and `alg*`, complex integrands), `dblquad`, `tplquad`, `nquad` (limits as numbers or programs),
  `quad_vec`, `cubature`, `fixed_quad`, `tanhsinh`, `nsum` and `qmc_quad`. The intervals of a round, and the inner
  integrals of a multiple one, are evaluated together. The program is evaluated in 64-bit arithmetic, and the numbers
  written in it keep their float64 digits, so SciPy's default tolerances are met; on a GPU without float64 (Apple's) that is slower per evaluation. For samples: `romb` and `cumulative_simpson`. The rules
  themselves: `newton_cotes`, `lebedev_rule` and `special.roots_legendre`.
- **`integrate.solve_bvp`**, SciPy's boundary value problems: `fun`, `bc` and, if you have them, their Jacobians are
  programs; unknown parameters, the singular term and the growing mesh are SciPy's.
  `interpolate.PPoly(sol["c"], sol["x"])` evaluates its solution and the derivatives.
- **SciPy's interpolator classes**, in `mojolearn.interpolate` and every language package: `CubicSpline`,
  `CubicHermiteSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `PPoly`, `BPoly` and `BSpline` with their `derivative`,
  `antiderivative`, `integrate`, `roots` and `solve`; `interp1d`, `RegularGridInterpolator`, `RBFInterpolator`,
  `NearestNDInterpolator`, `LinearNDInterpolator` and `CloughTocher2DInterpolator`; `BarycentricInterpolator` and
  `KroghInterpolator` with `derivative` and `derivatives`; `UnivariateSpline`, `InterpolatedUnivariateSpline` and
  `LSQUnivariateSpline`. `make_interp_spline`, `make_lsq_spline` and `make_smoothing_spline` answer a `BSpline`, as SciPy's
  do, in every language; in Python it still unpacks into t, c and k.
  Pieces are added with `extend`, knots with `insert_knot`, nodes with `add_xi`, other values set with `set_yi`, another
  smoothing with `set_smoothing_factor`, which change the object in Python, as SciPy's, and answer the changed one in the
  other languages; `UnivariateSpline` has `get_knots`, `get_coeffs` and `get_residual`. The classes' constructors from
  something else are there too: `PPoly.from_spline`, `BPoly.from_derivatives`, `BSpline.basis_element`,
  `BSpline.from_power_basis` and the rest in Python, and the functions `ppoly_from_spline`, `bpoly_from_derivatives`,
  `bspline_basis_element`, `bspline_from_power_basis` in the other languages, which answer the object.
- **Points as a tuple of coordinate arrays**: `griddata(points, values, (X, Y))` and `interpn` take one array per
  dimension, which broadcast, and the objects take them as arguments of a call, `surface(X, Y)`. `splev`'s `ext` also takes SciPy's words, `'zeros'` for 1.
- **Surfaces through scattered points on their Delaunay triangulation**: `LinearNDInterpolator` in two to ten
  dimensions, `CloughTocher2DInterpolator` in the plane, and `griddata` with `method='linear'` and `'cubic'`, which was
  refused beyond a line. A polygon of points on one circle is cut from its lowest row, the same on every device.
- **The functions of `mojolearn.interpolate`**, in float64, on the CPU or the GPU: numpy's `interp`; the B-splines' `splev`,
  `splder`, `splantider`, `splint`, `sproot`, `spalde` and `insert` and their fits (`make_interp_spline`, `make_lsq_spline`,
  `make_smoothing_spline`, `splrep`); `barycentric_interpolate`, `krogh_interpolate`, `lagrange`, `pade`;
  `interpn` on a rectangular grid; `griddata` for scattered points.
  `make_lsq_spline` solves by QR (its default, as SciPy's) or by the normal equations; `make_interp_spline`, `splrep` and
  `insert` also take periodic splines.
- **`integrate.odeint`**, SciPy's older signature, options and `infodict`, by LSODA, and **`solve_ivp(method='LSODA')`**:
  Adams' methods and BDF, changed for one another as the problem turns stiff or stops being so.
- **`minimize(method='COBYLA')` and `minimize(method='COBYQA')`**, SciPy's two methods that read no gradient, with bounds,
  linear constraints and constraints that are programs; and `optimize.fmin_cobyla`.
- `shgo` takes `sampling_method='simplicial'`; `basinhopping` takes minimize's other methods for its local searches;
  `least_squares` takes `tr_solver='lsmr'` with `tr_options`; `qmc_quad` takes `log=True`.
- `minimize(method='Nelder-Mead')` and `fmin` take `initial_simplex`; `shgo` takes `constraints` and SciPy's `options`;
  `dual_annealing` takes minimize's methods for its local searches; `nquad` takes tolerances, a limit and break points
  for each variable; `quad` takes `wopts`, the moments of an earlier call.
- **`linprog` takes SciPy's `highs`, its default, `highs-ds` and `highs-ipm`.** `highs` and `highs-ds` run a dual simplex method,
  `highs-ipm` an interior-point method that ends at a vertex, the same on every device, with HiGHS's two feasibility
  tolerances; `integrality` is served by branch and bound. Without `maxiter` the limit on the pivots
  now grows with the problem. `presolve=True`, SciPy's default, is taken: it does not change the answer.
- **`linprog` checks its data and answers `lower` and `upper`.** An infinity or NaN in the costs or constraints is
  refused in SciPy's words (it used to come back as a solution), and the simplex method answers the bounds'
  residuals and marginals as SciPy's HiGHS result does.
- **`optimize.isotonic_regression`.** SciPy's form of isotonic regression (fit, pools and pool weights), on the same
  body as `isotonic.isotonic_regression`.

### Image processing

- **`ndimage`, SciPy's module.** `zoom`, `map_coordinates`, `spline_filter`, `spline_filter1d` (from `image`) and
  `affine_transform`, `binary_fill_holes`, `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing` (from
  `medimg`) moved to `ndimage`, with SciPy's signatures; the old names are gone. The binary functions answer bool
  arrays and take bool inputs, the interpolation answers a float64 input in float64, and `ndimage.label` is SciPy's
  labelling (`medimg.label`, scikit-image's, stays).
- **`ndimage` filters.** `correlate`, `convolve`, `gaussian_filter`, `uniform_filter`, `minimum_filter`,
  `maximum_filter` and their `1d` forms, `prewitt`, `sobel`, `laplace`, `gaussian_laplace`,
  `gaussian_gradient_magnitude`, `generic_gradient_magnitude` (`derivative` is `'sobel'` or `'prewitt'`),
  `median_filter`, `rank_filter` and `percentile_filter`, with every boundary `mode`, `origin` and `axes`; the Fourier
  filters `fourier_gaussian`, `fourier_uniform`, `fourier_ellipsoid` and `fourier_shift`; `shift` and `rotate`.
- **`ndimage` morphology and distances.** `grey_erosion`, `grey_dilation`, `grey_opening`, `grey_closing`,
  `morphological_gradient`, `morphological_laplace`, `white_tophat`, `black_tophat`, `binary_hit_or_miss`,
  `binary_propagation`, `generate_binary_structure`, `iterate_structure`, `distance_transform_edt`,
  `distance_transform_cdt` (a structure as its metric too) and `distance_transform_bf`; the Euclidean distances are exact
  to the last float64 bit. `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing` and
  `binary_fill_holes` take a structure of any lengths, `origin` and `axes`, and all but the last a `mask`;
  `binary_fill_holes` and `label` take up to eight dimensions.
- **`ndimage` measurements** of an array by its labels: `sum_labels`, `mean`, `variance`, `standard_deviation`,
  `minimum`, `maximum`, `extrema`, `minimum_position`, `maximum_position`, `median`, `center_of_mass` and `histogram`,
  in float64, the labels broadcast against the input; `find_objects`, `value_indices` and `watershed_ift`.
- **`ndimage` functions of a function of yours** (`generic_filter`, `generic_filter1d`, `vectorized_filter`,
  `generic_laplace`, `geometric_transform`, `labeled_comprehension`) take it as a saved `mojolearn.ops` program in an
  `optimize.UserObjective`, evaluated on the CPU or the GPU for every window, line, place or label side by side in
  64-bit arithmetic; a Python function is refused.

### Sparse matrices and rotations

- **SciPy's sparse constructors.** `sparse.kron`, `kronsum`, `hstack`, `vstack`, `block_array`, `bmat`, `block_diag`,
  `eye`, `eye_array`, `identity`, `diags`, `diags_array`, `spdiags`, `tril`, `triu`, `random`, `rand`, `random_array`,
  `swapaxes`, `permute_dims`, `matrix_transpose` and `find`, on the CPU and every GPU, answering csr, csc, coo, dia or
  bsr in SciPy's element types.
- **`sparse.save_npz` and `sparse.load_npz`** write and read SciPy's own `.npz` files; a truncated file or one that
  holds no sparse matrix is refused with the reason.
- **`spatial.transform`.** `Rotation` with quaternions, matrices, rotation vectors, modified Rodrigues parameters, Euler
  and Davenport angles, products, powers, `apply`, `mean`, `reduce`, `align_vectors` and the symmetry groups; `Slerp`,
  `RotationSpline` and `RigidTransform`, in float64, on the CPU and every GPU, with the same bits on each.

### Several GPUs

- **`devices` is a parameter of the estimator.** The estimators the `parallel_classical`, `parallel_ensemble`,
  `parallel_forecasting`, `parallel_gaussian_process`, `parallel_graph` and `parallel_preprocessing` functions drove
  take `devices` (and, where it applies, `trees_per_shard`, `columns_per_shard`, `rows_per_shard` or
  `series_per_shard`) as constructor parameters: `RandomForestClassifier(devices=[0, 1]).fit(X, y)` in place of
  `parallel_ensemble.fit_forest(...)`. `bootstrap`, `permutation_test`, `monte_carlo_integrate` and `cross_val_score`
  take `devices=`. The modules `parallel_classical`, `parallel_forecasting`, `parallel_gaussian_process`,
  `parallel_graph`, `parallel_model_selection` and `parallel_preprocessing` are gone; `device_plan_log` is at the top
  level. The answers are the one-device answers; `sample_weight` is honoured; `set_params(devices=...)` applies to a
  fitted model's next call; an estimator inside a `Pipeline` or a search keeps its devices; a CPU install runs the
  ordinary fit.
- **The multi-GPU holder classes are `devices` too.** `ParallelForestPredictor`, `ParallelQueries`,
  `ReferenceShardedNeighbors`, `DistributedIVFIndex` and `ParallelCausalLM` are gone, with the modules
  `parallel_ensemble`, `parallel_neighbors`, `parallel_neighbors_reference`, `parallel_ivf` and
  `models.parallel_causal_lm`. The forests' `predict` and `predict_proba` spread their groves over their `devices`
  (with `inference_engine='parallel_groves'`); `NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor` and
  `KernelDensity` take `devices` and `rows_per_shard` for their queries, and the k-NN estimators
  `reference_rows_per_shard` to split their fitted rows; `IVFIndex(devices=...)` splits its stored rows for search;
  `CausalLM(..., devices=...)` and `CausalLM.load(..., devices=...)` place one layer on each listed device. The
  per-device copies, blocks and index parts are made once per fit and reused by every later call.
  Changed with them: `DistributedIVFIndex.from_index(index, devices)` and `ParallelCausalLM.load(path, layer_devices)`
  are gone (`layer_devices` is `devices`); `ParallelQueries.query(method=...)` is the estimator's own `kneighbors`,
  `radius_neighbors`, `predict`, `predict_proba` or `score_samples`; `query_rows_per_shard` is `rows_per_shard`, and
  `reference_rows_per_shard=None` now means no split of the fitted rows (was an even split over the devices); the
  holders' `last_shards_` and DistributedIVFIndex's `_index_sha256` are gone (the placement is in `device_plan_log`),
  while `IVFIndex.n_candidates_` answers a search over devices too. Refused in words with several devices:
  `kneighbors()` and `radius_neighbors()` with `X=None`, `radius_neighbors` with `reference_rows_per_shard`, an IVF
  search with a filter, a forest's predict with another `inference_engine` than `'parallel_groves'` (in a `fast`
  install `'auto'` is that engine), and a `KernelDensity`, forest or `IVFIndex` with `devices` inside a `Pipeline` or a
  search.
- **`ParallelByteLanguageModelTrainer` is `LanguageModelTrainer(devices=...)`.** The class is gone; the trainer takes
  `devices`, `logical_shards`, `pool_optimizer` and `schedule` (also on `from_checkpoint`, `from_checkpoint_binary` and
  `from_checkpoint_bytes`; a checkpoint holds the model and optimizer state, not the shard count, so a restore names
  the `logical_shards` to continue with), and the module `parallel_training` is gone with
  `ParallelByteLanguageModelTrainer.from_checkpoint`. `train_step(ids)` takes
  `logical_shards * batch` rows, one shard per `batch` rows in order, and returns one loss, the row-weighted mean of
  the shards' losses; each shard's loss is `shard_losses_`. `state_dict()` returns the one model's state and
  `export_gradients()` the gradient the step applied (the per-replica `rank=` forms and `export_raw` are gone); its
  checkpoints are the ordinary trainer's (`checkpoint()` and its own format are gone). `set_lr`, `train_step_from`,
  `shard_gradient`, `apply_gradient`, the fold methods and the ownership reports are the trainer's when it has
  devices. A `cross_vendor.Worker`'s `trainer` and `cross_vendor.state_hash(trainer=)` take such a trainer. Gone with
  the class: the attribute `has_device_fold` (schedule `'replica'` says it), the resolved `pool_optimizer` attribute
  (the parameter answers what was given), and the `reduction` and `logical_shards` outputs of `train_step`. One
  device, `devices=[d]`, trains through the one-replica session (the split methods and `schedule='offload'` need it);
  `devices=None` is the ordinary trainer.

### Numerics

- **`identical` Monte Carlo risk:** the Frank copula's sampling and its conditional keep their value over the whole
  float32 range of their argument. Their bits change, on every device together.
- **`special.logsumexp`, `special.softmax` and `special.log_softmax`** for plain arrays, with SciPy's names and
  parameters (`axis` as an int or a tuple, `b`, `keepdims`, `return_sign`), on the CPU and every GPU. They are the
  same computation the Session's `logsumexp` / `softmax` / `log_softmax`, the mixtures, kernel density, the
  classifiers' probabilities, attention and the CTC loss use: one sum order for every vendor, so their bits change
  together (the exponential sums of softmax rows, the Gaussian mixture E-step and the CTC normaliser now use the same
  32-slot order on every device). Edge cases follow SciPy: a weighted sum whose result is infinite is NaN where a
  zero weight meets an infinite or NaN element (SciPy falls back to the plain sum there), the sign is NaN for a NaN
  sum, and softmax / log_softmax refuse an empty reduction as numpy does.
- **`linalg.eigh_tridiagonal` and `linalg.eigvalsh_tridiagonal`** with SciPy's names and parameters (`eigvals_only`,
  `select` 'a' / 'v' / 'i' with `select_range`, `check_finite`, `tol`, `lapack_driver`, batches of matrices), on the
  CPU and every GPU. Float32 input runs the tridiagonal step of `linalg.eigh` and of the Lanczos solves (bisection
  and twisted vectors); float64 input runs the step behind `signal.windows.dpss` (bisection and inverse iteration),
  now one computation for both, reading the matrix from arrays (the tapers keep their values). Each eigenvector's
  sign is fixed (its largest entry positive); every `lapack_driver` word SciPy takes gives the same decomposition by
  this one method.
- **`linalg.eigh` takes SciPy's parameters, and `linalg.eigvalsh` is added.** `eigh(a, b=None, *, lower=True,
  eigvals_only=False, overwrite_a=False, overwrite_b=False, type=1, check_finite=True, subset_by_index=None,
  subset_by_value=None, driver=None)` as `scipy.linalg.eigh`, with stacks of matrices; numpy's `UPLO` keyword is
  gone (`UPLO='U'` is `lower=False`). `eigvalsh` returns the eigenvalues alone. Both run the same Jacobi as before
  (the default call gives the same values); the generalized problem (`b`) and SciPy's driver words are served.
- **A Python int outside int64 given to a function as its array is refused** (`OverflowError`). Its low 64 bits were
  used before, so the function answered for another number.
- **`LanguageModel(parameters=...)` takes a dict of PyTorch tensors in Python.** It raised a `TypeError` before.

### Signals and integrals

- **`fft` follows SciPy's signatures** (`scipy.fft`): the transforms are `fft(x, n=None, axis=-1, norm=None,
  overwrite_x=False, workers=None, *, plan=None, out=None, device=None, pairs=False)` and the n-dimensional ones
  `fftn(x, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, plan=None, ...)` (the input was numpy's
  `a`; `out` was the fifth positional argument). `overwrite_x` changes nothing (the input is never written);
  `workers` is checked as SciPy checks it (0, or a negative count beyond the CPU's cores, is refused in SciPy's words)
  and every accepted value gives the same answer (every core is used); a `plan` other than None is refused as SciPy
  refuses it. `fftfreq` and `rfftfreq` take `xp=None`. `fftshift` and `ifftshift` keep the input's dtype, every
  numeric dtype from bool to complex128, its bytes moved unchanged (they were cast to float32).
  The transforms' results stay complex64 / float32.
- **Every estimator of pyRiemann's `covariances`** in `signal.covariances`: `estimator='sch'` (Schaefer and Strimmer's
  shrinkage), `'hub'`, `'stu'` and `'tyl'` (the M-estimators of Huber, Student and Tyler, with pyRiemann's warning
  "Convergence not reached") and `'mcd'`, the raw minimum covariance determinant of each epoch, from the fit `MinCovDet`
  and `Xdawn(estimator='mcd')` run. The epochs are estimated together. `MinCovDet` and `EllipticEnvelope` refuse a support
  whose covariance is 0 while rows are left out, in scikit-learn's words, which `covariance.fast_mcd` answers, as
  scikit-learn's; they warn of rows that are not of full rank and, as `fast_mcd` does, of a search whose determinant rose.
  On a GPU their support and distances stay there from the search to the reweighting.
- **More of `scipy.fft`.** `dct`, `idct`, `dst`, `idst` and their forms over several axes `dctn`, `idctn`, `dstn`,
  `idstn` (types 1 to 4, `norm`, `orthogonalize`, real or complex input, any length), `hfft2`, `hfftn`, `ihfft2`,
  `ihfftn`, the fast Hankel transform `fht`, `ifht`, `fhtoffset`, and `next_fast_len`, `prev_fast_len`, with SciPy's
  names and arguments. The transforms run on the library's own FFT, so the same bits come out on every device. One
  difference from SciPy: `orthogonalize` holds for a complex input too.
- **`scipy.signal`'s filter designs and forms.** `iirfilter`, `ellip`, `bessel`, `iirdesign`, the orders `buttord`,
  `cheb1ord`, `cheb2ord`, `ellipord`, the prototypes `buttap`, `cheb1ap`, `cheb2ap`, `ellipap`, `besselap`, the
  transforms `bilinear`, `lp2lp`, `lp2hp`, `lp2bp`, `lp2bs` and their `_zpk` forms; `firwin2`, `firls`, `remez`,
  `kaiserord`, `kaiser_beta`, `kaiser_atten`; `tf2zpk`, `tf2sos`, `sos2zpk`, `tf2ss`, `ss2tf`, `zpk2ss`, `ss2zpk`,
  `normalize`; `residue`, `residuez`, `invres`, `invresz`, `unique_roots`; and `lfiltic`. A design works in float64 on
  the filter's own numbers, on the CPU for every device, so it is the same everywhere. The roots of a polynomial come
  by ascending real part, a complex pair exactly conjugate; `firls` refuses bands that do not determine its taps.
- **`scipy.signal`'s responses, 2-D convolutions, smoothers and waveforms.** `freqz`, `freqz_sos` (`sosfreqz`),
  `freqz_zpk`, `freqs`, `freqs_zpk`, `group_delay`; `convolve2d`, `correlate2d`, `correlation_lags`; `order_filter`,
  `medfilt`, `medfilt2d`, `savgol_coeffs`, `savgol_filter`; `chirp`, `gausspulse`, `sawtooth`, `square`, `sweep_poly`.
  Each element is computed in float64 in one fixed order, on every core of the CPU or one GPU thread each, so the same
  bits come out everywhere. Integer inputs of the 2-D convolutions and the smoothers come back as float64;
  `sawtooth`'s width and `square`'s duty are one number.
- **The rest of `scipy.signal`'s convolutions, windows, peaks, resampling and linear systems.** `fftconvolve`,
  `oaconvolve`, `deconvolve`, `sepfir2d`, `minimum_phase`; every function of `signal.windows` (`get_window` takes
  `taylor`, `chebwin`, `general_cosine` and `kaiser_bessel_derived` too), `check_COLA`, `check_NOLA`, `coherence`;
  `find_peaks`, `peak_prominences`, `peak_widths`, `argrelextrema`, `argrelmin`, `argrelmax`; `wiener`, `hilbert`,
  `hilbert2`, `envelope`, `decimate`, `resample`, `czt`, `zoom_fft`, `unit_impulse`, `max_len_seq`; and, on a system
  given as `(num, den)`, `(zeros, poles, gain)` or `(A, B, C, D)`, `lsim`, `impulse`, `step`, `dlsim`, `dimpulse`,
  `dstep`, `freqresp`, `bode`, `cont2discrete`. What goes over a signal's samples runs on the call's device, the same
  bits on every one. The transforms answer in float32; the peaks, the systems and the windows in float64. A system
  has any number of states, and the frequency response of `(A, B, C, D)` is solved at each frequency, not taken from the
  transfer function's coefficients; `argrelextrema` takes its comparison by name.
- **`signal` follows SciPy 1.18.** Window names may end in `'_periodic'` or `'_symmetric'` (`'hann_periodic'`),
  which fixes the window's symmetry whatever `fftbins` (or the function's own choice) says, in `get_window`, `firwin`,
  `resample_poly` and every spectral function; `welch`, `csd`, `stft` and `istft` default to `'hann_periodic'` and
  `spectrogram` to `('tukey_periodic', 0.25)`, SciPy 1.18's spellings of the same windows. `filtfilt(method='gust')`
  (Gustafsson's initial conditions, with `irlen`) is served, computed whole on the call's device, and
  `istft(input_onesided=False)` inverts a two-sided
  STFT into a complex64 signal; `istft` warns as SciPy does when the nonzero overlap-add condition fails, and the
  spectral functions warn when `nperseg` is cut to the signal's length; an empty signal answers empty arrays.
  `convolve` and `correlate` of two integer or bool arrays sum them exactly in 64-bit integers and answer in NumPy's
  result type (int64, int32, or bool for two bools), whatever the method (`'fft'` is an exact number-theoretic
  transform for them); they were float32, rounded above 2**24.
  `lombscargle(normalize='amplitude')` answers one complex128 value per frequency (it was float64 (re, im) pairs).
  `dpss` moved to `signal.windows.dpss`, SciPy's module; `signal.dpss` is gone. The filter docstrings state their
  float32 arithmetic. Bits change for integer and bool convolutions and for the outputs that are now complex; the
  float paths keep theirs. `welch` and `csd` take `average='median'` (for each frequency the median over the
  segments, of the real and imaginary parts separately for `csd`, divided by SciPy's median bias), and `csd` takes x
  and y of different shapes as SciPy does: the axes other than `axis` broadcast and the shorter signal is
  zero-padded along `axis`. `get_window` and every function given a window name refuse a bad name, parameters a
  window does not take, a missing parameter and a length that is not a positive integer in SciPy 1.18's words.
  `get_window` takes a bool `Nx` as the integer it is (`True`: one point) and refuses an `fftbins` that is not a
  bool, as SciPy 1.18 does.
- **`signal.detrend`, `signal.convolve`, `signal.correlate`**, as SciPy names them: detrend with breakpoints,
  convolution and cross-correlation of arrays of any rank with the modes `full`, `same` and `valid` and the methods
  `direct`, `fft` and `auto` (SciPy's choice rule), on the CPU and every GPU with the same bits. `detrend` is the
  detrend `welch`, `periodogram`, `csd`, `spectrogram`, `stft` and the multitaper spectra already ran; their segments'
  sums now take the same fixed order of runs of 1024 samples, so their bits change for segments longer than that, on
  every device together, and a one-sample segment's linear trend is the sample itself (its detrended value 0, as
  SciPy's least squares gives) where it was NaN. `convolve` and `correlate` take float, integer and bool arrays (SciPy's
  `auto` choice for floats and for two bools; an integer input always goes `direct`, the exact answer SciPy's
  integer rule is after) and refuse complex ones.
- **`signal.zpk2tf`, `signal.zpk2sos`, `signal.sos2tf`**: the conversions between zeros and poles, transfer functions
  and second-order sections, in float64; `zpk2sos` takes SciPy's `pairing` (`nearest`, `keep_odd`, `minimal`) and
  `analog`.
- **`integrate.trapezoid`, `integrate.cumulative_trapezoid`, `integrate.simpson`** for sampled data along any axis,
  in float64, every sum compensated and in one fixed order on every device. `metrics.auc`, the uplift curves' areas
  and the integrated Brier score run the same trapezoid; the integrated Brier score's terms now halve after the
  product, as the others do, so its bits can change in the last place where a product underflows.
- **`quantile`, `percentile`, `median`, `nanquantile`, `nanpercentile` and `nanmedian`** for plain arrays, with
  numpy's names and parameters (`q` as a number or an array, `axis` as an int or a tuple, `keepdims`, and all thirteen
  `method` names), on the CPU and every GPU. They use the same interpolation and median the QuantileTransformer,
  RobustScaler, KBinsDiscretizer and the single-cell recipes use, with numpy's own formula for each method evaluated
  the same way on every device, so the same bits come out everywhere. The values are compared and interpolated in
  float32.
- **`cumsum` and `cumprod`** for plain arrays, with numpy's names and parameters (`axis`, `dtype`) and numpy's result
  dtypes, on the CPU and every GPU: a float32 array gives float32, a float64 array float64, a bool or signed integer
  array int64 and an unsigned one uint64 (numpy's platform integer); `dtype=` names float32, float64 or any of the
  eight integer types as the accumulator and result. Integer sums and products are exact and wrap around on overflow
  as numpy's do, so they equal numpy's. `dtype=` takes numpy's names and its types (`numpy.int64`, `int`, `float`); a
  floating array with an integer `dtype` is truncated toward zero, as numpy's cast does. A float16 array gives
  float32 (numpy gives float16). The same computation as the Session's `cumsum` and
  `cumprod`, in one fixed order on every device: the running sum adds blocks of 64 values left to right, then the
  earlier blocks' total (up to 64 values along the axis that is numpy's order; past 64 a float result can differ
  from numpy's in the last bits), and the running product is formed in doubling steps (from three values a float
  result can differ from numpy's in the last bits).
- R: the top-level `quantile`, `median`, `cumsum` and `cumprod` are `quantile_()`, `median_()`, `cumsum_()` and
  `cumprod_()`, so that attaching the package masks none of R's own functions; `percentile()` is the new plain-array
  function, and the survival estimators' `percentile` method is now called with `percentile_method()` (was
  `percentile()`).

### Hierarchical clustering

- **Mojolearn's own arguments are keyword-only** on the SciPy-named functions of `cluster.hierarchy` (`device`)
  and `sparse.csgraph` (`numeric_mode`), so a call written for SciPy with positional arguments means what it means in
  SciPy. The same holds for every other function that took one positionally: `cluster.linkage_tree` and
  `get_bin_seeds`, `covariance.fast_mcd`, `causal.compute_propensity_score` (`device`); `refine`,
  `shared_neighbors_graph`, `clip_grad_norm_`, `layer_norm_forward` / `_backward` and the `training` functions
  (`numeric_mode`). `clip_grad_norm_` takes `foreach` fifth, as PyTorch does.

- **`cluster.hierarchy`**, as SciPy names it: `linkage` (from a condensed distance matrix or from observations;
  methods `single`, `complete`, `average`, `weighted`, `centroid`, `median` and `ward`), `fcluster` (every criterion),
  `cophenet`, `leaves_list` and `inconsistent`, on the CPU and every GPU, with the same bits everywhere. `linkage`
  runs the merge loop `AgglomerativeClustering` runs.
- **`AgglomerativeClustering.linkage_matrix_`** (added by Mojolearn; scikit-learn has no such attribute): the fit's merges as SciPy's linkage matrix (with
  `compute_distances=True` or a `distance_threshold`), ready for a dendrogram; built when read, never at fit.
- **Graph algorithms with SciPy's names.** `sparse.csgraph.laplacian`, `shortest_path`, `dijkstra` and
  `minimum_spanning_tree` are new, and `connected_components` moved from the top level to
  `sparse.csgraph.connected_components` (the top-level name is gone); scikit-learn's
  `utils.graph.single_source_shortest_path_length` is new beside them. They run on the CPU and every GPU with the
  same bits, ties fixed (the lower node wins a shortest-path tie; a spanning tree's ties go by weight, then the nodes).
  `laplacian` returns the form it was given, as SciPy does (a dense array for a dense graph, CSR for a sparse one);
  an unweighted single-source search runs breadth first, in parallel on every device. SpectralClustering,
  LabelSpreading, Isomap, the hierarchical clusterings and FlowSOM use the same code: LabelSpreading
  and FlowSOM results change where weights tie or round differently.

### Linear models

- **`LarsCV`, `LassoLarsCV` and `LassoLarsIC`.** The LARS path's alpha chosen by cross-validation (the mean squared
  error of the left-out rows along each split's path, on the merged grid of the paths' alphas: `cv_alphas_`,
  `mse_path_`) or by the AIC or BIC of each step of one LassoLars path (`criterion_`, `noise_variance_`), then the
  path of all rows down to it (`alphas_`, `coef_path_`, `active_`). They fit with the LARS code Lars and LassoLars
  use, on the CPU and every GPU.
- **`RidgeClassifierCV`.** With `cv=None` the efficient leave-one-out of RidgeCV on the {-1, 1} coded classes (one
  alpha for every class), otherwise the accuracy over the splits (stratified folds for an integer `cv`); then
  RidgeClassifier at `alpha_`. `cv_results_` (with `store_cv_results=True`) holds each sample's leave-one-out squared
  error for each coded class and alpha, shape `(n_samples, n_targets, n_alphas)`, as scikit-learn's.
- Behaviour change: `RidgeCV.cv_results_` (with `store_cv_results=True`) is each sample's leave-one-out squared error
  for each alpha, shape `(n_samples, n_alphas)`, as scikit-learn's; before, it was the mean over the samples. With
  one alpha the leave-one-out runs as well, in `RidgeCV` and `RidgeClassifierCV`, so `best_score_` is its score
  whether or not the errors are kept (it was 0).
- A saved `Lasso` or `ElasticNet` keeps `selection`, `random_state`, `positive`, `precompute` and `warm_start`: a
  loaded model answers them in `get_params()` and fits again with them.
- `LassoLarsIC(positive=True)` estimates the noise variance with the non-negative least-squares fit, as scikit-learn
  does, also when `max_iter` stops the path before its end.
- **scikit-learn's functions**: `linear_model.ridge_regression` (Ridge's solve), `linear_model.lars_path` and
  `lars_path_gram` (the LARS path, from X or from given statistics), `linear_model.lasso_path` and `enet_path` (the
  warm-started coordinate-descent path LassoCV and ElasticNetCV run, with each alpha's duality gap),
  `isotonic.isotonic_regression`, `isotonic.check_increasing` and `svm.l1_min_c`, each on the code of the class it
  belongs to.
- LassoCV, ElasticNetCV, `lasso_path` and `enet_path` with `positive=True` start their alpha grid at the largest
  positive correlation, as scikit-learn's: results of a positive fit with the default grid change.
- On a GPU the cross-validated forms keep their rows on the device: LarsCV, LassoLarsCV, LassoLarsIC and
  RidgeClassifierCV take each split's rows there and sum residues and count correct classes there. Before, every
  split's predictions came back to the host to be summed. The sums use a fixed order, so mse_path_ and the chosen
  alphas change in their last bits. With `cv=None`, RidgeClassifierCV makes one leave-one-out pass for every class
  from one factorization per alpha, and keeps that fit (scikit-learn's _RidgeGCV) instead of fitting again.
- `check_increasing` warns as scikit-learn does when the Fisher-z confidence interval of Spearman's rho spans zero.
- The classifiers' `score` counts correct predictions on the device.
- `l1_min_c` computes Y'X in one pass on the device instead of running a least-angle fit for each class.
- Behaviour change: the FutureWarnings of `lasso_path` and `enet_path` (`n_alphas`, `alphas=None`) are raised as
  UserWarning, because the library's notices have no FutureWarning category yet.

### Thresholds, calibration and scorers

- **scikit-learn's threshold functions.** `metrics.confusion_matrix_at_thresholds` (the true and false negatives
  and positives at every distinct score) and `metrics.metric_at_thresholds` (a metric at every threshold), on the
  counts `roc_curve` uses, on the CPU and every GPU with the same bits. `metric_at_thresholds` takes the metric by
  name, or this library's metric function itself: `accuracy_score`, `balanced_accuracy_score`, `cohen_kappa_score`,
  `f1_score`, `fbeta_score`, `hamming_loss`, `jaccard_score`, `matthews_corrcoef`, `precision_score`,
  `recall_score` or `zero_one_loss`, with their numeric arguments in `metric_params`
  ([Thresholds, calibration and scorers](docs-site/user_guide/metrics_thresholds.md)).
- **`calibration.calibration_curve`**, as scikit-learn names it: uniform or quantile bins, the fraction of positives
  and the mean probability of every bin that holds a sample, on the CPU and every GPU.
- **`metrics.consensus_score`** compares two biclusterings: the Jaccard coefficient of every pair of biclusters,
  matched one to one by the linear sum assignment below.
- **`optimize.linear_sum_assignment(cost_matrix, maximize=False)`**, SciPy's: the best one-to-one matching of a
  square or rectangular cost matrix, by SciPy's algorithm step by step (ties broken as SciPy breaks them), the same
  answer on every machine. consensus_score runs the same code.
- `metrics.precision_recall_curve` refuses `pos_label=None` with labels other than {0, 1} or {-1, 1} in scikit-learn's
  words on both of its routes.
- **`metrics.check_scoring`** answers the scorer for an estimator and a scoring argument, as `get_scorer` does for a
  name, and `None` (the estimator's own score) when no scoring is given.

### Neighbor graphs and what fits compute on the way

- **`neighbors.sort_graph_by_row_values`**, scikit-learn's: each row of a sparse graph reordered by increasing value,
  ties kept in their stored order, on the CPU and every GPU; it runs the sort `radius_neighbors(sort_results=True)`
  runs. As in scikit-learn the graph must be sparse, and a CSC or COO graph is converted only with `copy=True`.
- **`UMAP._knn_indices`, `_knn_dists`, `_sigmas` and `_rhos`**, umap-learn's: the nearest neighbors the neighbor
  graph was built from (each row first) and the bandwidth and local connectivity distance of each row. They are
  built together with `graph_` the first time any of the five is read; a fit that never reads them keeps and
  computes nothing more.
- **UMAP model files keep what `graph_` is built from** (format `mojolearn-umap-2`): a loaded model answers `graph_`,
  `_knn_indices`, `_knn_dists`, `_sigmas` and `_rhos` as the fitted one did.
- **`HDBSCAN(gen_min_span_tree=True)`** keeps the mutual reachability minimum spanning tree the fit builds, as the
  hdbscan package does: `minimum_spanning_tree_` is its `to_numpy()` table (from, to, distance), on the CPU and every
  GPU with the same edges. The tree is saved with the model (format `mojolearn-hdbscan-4`).
- **`IncrementalPCA.get_covariance` and `get_precision`**, scikit-learn's, from the same code as PCA's.
- **`IncrementalPCA.noise_variance_`** follows scikit-learn's rule: 0 when `n_components` equals the last batch's
  number of rows or the number of features, else the mean of the explained variances past the kept components, over
  as many as the batch's singular values. Results that read it change where a batch has fewer rows than features or
  exactly `n_components` rows.

### PyTorch's conventions in the Session

- **`Session.linear` takes PyTorch's `(out_features, in_features)` weight**, as `torch.nn.functional.linear`:
  `x @ weight.T + bias`. A weight given in the old `(inputs, outputs)` layout is refused when it is not square and
  gives another answer when it is: transpose it once (`W.T`). The weight is read through the matrix product's
  strides, so nothing is copied per call. `Session.load_weights` loads a PyTorch linear weight as it is.
- **`Session.multihead_attention` takes a `torch.nn.MultiheadAttention`'s weights as they are**: `in_proj_weight`
  `(3 * embed_dim, embed_dim)` with the query, key and value rows, `out_proj_weight` `(embed_dim, embed_dim)`, and
  for cross-attention the pair `(embed_dim, embed_dim)`, `(2 * embed_dim, kdim)`.
- **`Session.cross_entropy` has `torch.nn.functional.cross_entropy`'s signature**: `(input, target, weight=None,
  size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0)`, then the keyword-only
  `probabilities` and `position_weight`. `weight` is one value per CLASS (it was one per position, which is now
  `position_weight`; `class_weight` is gone), and targets equal to -100 are ignored by default (they were refused).
  `ignore_index=None` refuses every target outside the classes, as before.
- **`mojolearn.cross_entropy` takes torch's names and order**: `(input, target, weight=None, size_average=None,
  ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0, *, num_items=None, return_grad=False,
  numeric_mode=None, device=None)`; the arrays were `logits` and `targets`.
- **`Session.backward` adds to the stored gradients**, as PyTorch's `backward` accumulates into `.grad`:
  `backward(loss, *, create_graph=False)`, PyTorch's signature (the `accumulate` keyword is gone: `zero_grad()` then
  `backward` replaces). Call `zero_grad()` (or `reset()`) before each step's backward. A tensor with no stored
  gradient takes the new one as it is, so code with one backward per step gives the same values.
  `zero_grad(set_to_none=True)` as PyTorch's; `set_to_none=False` sets the gradients to zeros.
- **One cross-entropy body.** `Session.cross_entropy` over class codes (the default call, with `ignore_index=-100`,
  and with a per-class `weight`) and `mojolearn.cross_entropy` run one fused class loss: one row launch, one sum
  and one one-word step forward, one row launch backward; an ignored target contributes no loss and no gradient
  and is left out of the mean, a weighted mean divides by the kept targets' weights. Label smoothing, class
  probabilities and `position_weight` take the general class loss. `mojolearn.cross_entropy` accepts `weight=` in
  every build and on every device (an identical library refused it), gives PyTorch's NaN for a mean over no kept
  target (it was refused) and passes non-finite logits through as PyTorch does (they were refused). Bits change
  for both functions on every device together.
- **`Session.embedding` takes `torch.nn.functional.embedding`'s order**: `(input, weight, padding_idx=None,
  max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)`: the ids first (an id array, or an ids()
  tensor), then the table (it was `(table, ids, padding_idx)`). `training.embedding_forward` takes `(input, weight)` too (it was
  `(weight, ids)`), its `numeric_mode` keyword-only.
- **`Session.layer_norm` and `Session.rms_norm` take PyTorch's signatures**: `layer_norm(input, normalized_shape,
  weight=None, bias=None, eps=1e-5)`, `rms_norm(input, normalized_shape, weight=None, eps=None)`. `normalized_shape`
  is required and names the last axis's length (an int or a list of one int; more than the last axis is refused);
  a missing weight scales by 1 and a missing bias shifts by 0. `rms_norm`'s default `eps` is float32's machine
  epsilon, 2**-23, as PyTorch's (it was 1e-6): bits change for calls that relied on the default.
- **`Session.attention` takes `torch.nn.functional.scaled_dot_product_attention`'s signature**: `(query, key, value,
  attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)` (it was `(q, k, v, mask, causal,
  scale)`). Grouped-query attention, a query head count that is a multiple of the key/value heads, is asked for
  with `enable_gqa=True`, as PyTorch; with the default the head counts must be equal. `dropout_p` other than 0.0 is
  refused.
- **`Session.huber` is `Session.huber_loss`**, with `torch.nn.functional.huber_loss`'s order `(input, target,
  reduction='mean', delta=1.0, weight=None)` (it was `huber(prediction, target, delta, reduction, weight)`).
- **`clip_grad_norm_` takes PyTorch's order and default**: `(grads, max_norm, norm_type=2.0,
  error_if_nonfinite=False, foreach=None, *, numeric_mode=None, device=None)`. With `error_if_nonfinite=False` (the
  default, as PyTorch) a non-finite total norm is returned and the gradients are scaled all the same (by 0 for an
  infinite norm, by NaN for a NaN one); `error_if_nonfinite=True` raises, as before every call did.
- **A 1-D host array keeps its shape** in `Session.tensor`, `ids`, `state`, `upload` and a program's inputs: `(n,)`,
  as `torch.tensor`, which broadcasts as a row (it became an `(n, 1)` column, so a bias added to a square matrix was
  added down its columns). `Session.arange` returns a 1-D `(n,)` tensor too. The targets of `Program.fit` keep their
  one-per-row reading. Give an `(n, 1)` array where a column is meant.
- **`Session.argmax` / `argmin` take `torch.argmax`'s `(input, dim=None, keepdim=False)`**: with no `dim` the index
  into the flattened input (it was the last axis). NumPy's `axis` and `keepdims` are accepted for `dim` and
  `keepdim`; giving both spellings is refused.
- **`Session.take(input, index)` is `torch.take`**: `input` read flat, the result `index`'s shape. Slices along an
  axis, what `take(x, indices, axis)` did, are `Session.index_select(input, dim, index)`; `take`'s `axis` is gone.
- **`Session.flatten` is `torch.flatten(input, start_dim=0, end_dim=-1)`**: every axis by default (it kept the
  first, `start=1`).
- **`Session.equal(input, other)` is `torch.equal`**: one truth value, 1.0 when the shapes and every element are
  equal, else 0.0 (it was the elementwise comparison, a tensor, so `if s.equal(a, b):` was always taken). The
  elementwise comparison is `Session.eq(input, other)`.
- **`Session.pad` is `torch.nn.functional.pad(input, pad, mode='constant', value=None)`**: `pad` lists `(before,
  after)` pairs from the last axis backwards (it took ONNX's order: every axis's before count, then the afters).
- **The Session's binary operations take PyTorch's names** `input` and `other` (they were `a` and `b`): `matmul`,
  `add`, `sub`, `mul`, `div`, `minimum`, `maximum`, `where(condition, input, other)`, the comparisons and
  `logical_and` / `or` / `xor`; `outer(input, vec2)` as `torch.outer`. Positional calls are unchanged.
- **`Session.lstm` / `gru` / `rnn` differentiate the initial state and the final cell state, as PyTorch does**: in a
  recording session an `h_0` or `c_0` that requires a gradient receives it, and a loss through `return_state=True`'s
  `c_n` reaches every weight, `c_0` and the inputs (before, both terms were missing and no error was raised). Every
  cell (tanh, GRU, LSTM), both directions (`reverse`) and `lengths`. Bits change only for losses through `c_n`.
- **The Session's axis parameters are PyTorch's `dim` / `keepdim`**, with NumPy's `axis` / `keepdims` accepted as
  keyword-only aliases of the same parameter (giving both is refused): squeeze, unsqueeze, sum, mean, max, min, any,
  all, softmax, log_softmax, cat, split, cumsum, cumprod, cummax, cummin, topk, gather, logsumexp, stack, slice, var,
  std, sort, argsort; `permute(x, dims)` (alias `axes`). Positional calls are unchanged.
- **The Session's torch names, the old ones removed**: `concat(xs, axis)` is `cat(tensors, dim=0)`, `mse` is
  `mse_loss(input, target, ...)`, `mae` is `l1_loss`, `hard_sigmoid` is `hardsigmoid` (torch's slope 1/6 by default,
  `alpha` / `beta` keyword-only; `alpha=0.2` gives ONNX's HardSigmoid), `hard_swish` is `hardswish`, `leaky_relu`'s
  `alpha` is `negative_slope`, `permutation` is `randperm`. `Session.clip` is removed (use `clamp`) and
  `Session.bce_with_logits` is removed (use `binary_cross_entropy_with_logits`, whose weighted mean divides by the
  element count, as torch's).
- **`Session.embedding` returns `input.shape + (D,)`**, as `torch.nn.functional.embedding`: a `(b, t)` input gives
  `(b, t, D)` (it gave the flat `(b t, D)` rows); a 1-D input is unchanged.
- **The Session's reductions drop the reduced dims by default, as PyTorch's `keepdim=False`**: `sum`, `mean`, `max`,
  `min`, `any`, `all`, `var` and `std` of an `(m, n)` tensor over `dim=1` give `(m,)` (they kept `(m, 1)` for a
  tensor of at most two axes), and a reduction of every element is a 0-dim tensor (it was `(1, 1)`); `keepdim=True`
  keeps each reduced dim with size 1. `logsumexp`, `argmax` and `argmin` already followed PyTorch. The values and
  their bits are unchanged; only shapes change (a view, no data moves).
- **`Session.pow(input, exponent)` takes a number or a tensor, as `torch.pow`**: `s.pow(x, 2)` and `x ** 2` raise to a
  constant; a tensor exponent broadcasts as before. `Session.pow_scalar` is removed (its body is pow's number form;
  the same bits). In every language but Python, whose tensors are integer ids, give the number as a floating-point
  value.
- **`Session.clamp(input, min=None, max=None)` takes numbers or tensors for each bound, as `torch.clamp`** (number bounds
  were refused after `clip`'s removal; one bound of each kind works too), and with `min` greater than `max` sets every
  element to `max`, as torch (it was refused).
- **`Session.randperm(n)` returns integer positions**, a 1-D `(n,)` tensor of the Session's integer dtype (int32;
  torch's is int64), so it indexes directly: `s.index_select(x, 0, s.randperm(n))` shuffles the rows of x (it was an
  `(n, 1)` float column only `gather_rows` read). `Session.gather_rows` is removed: `index_select` gathers the same
  rows, and carries a gradient.
- **A Session's integer tensors keep their integers when they are moved**: `slice`, `split`, `cat`, `stack`, `roll`,
  `expand`, `tile`, `pad`, `where`, `index`, `index_select`, `take`, `tril`, `triu` and `masked_fill` answered zeros or
  a float's bits for them. `where` and `cat` of an integer and a floating-point tensor give floating-point values, as
  PyTorch's.
- **`numeric_profile` takes its per-part dict** in `CausalLM`, `CausalLM.load` and `TransformerBlock` (it was refused).
- **PyTorch's keywords and calls the Session refused are served**: `add(input, other, *, alpha=1)`,
  `div(input, other, *, rounding_mode=None)` ('floor', 'trunc'), `round(input, *, decimals=0)`,
  `softplus(input, beta=1.0, threshold=20.0)`, `squeeze` of a listed dim whose size is not 1 (left as it is, as
  torch), `expand` with -1 (keep that dim) and `matmul` with a 1-D operand (a row first, a column second, the added
  dim removed; two 1-D operands give a 0-dim dot product). Each composes the operations' own bodies, once per call; a call
  without the keyword does what it did.
- **`mojolearn.nn.functional`**, PyTorch's functional names over the session's operations: `F.relu(x)`,
  `F.linear(x, weight, bias)`, `F.conv2d`, the pools, the normalizations, `F.pad`, `F.interpolate`, the losses
  (`F.cross_entropy`, `F.mse_loss`, ...) and `F.scaled_dot_product_attention` (the session's `attention`), each the
  session method of that operation called on the session of its first argument (an `ops.Tensor`). Python only: in
  the other languages the session's methods are the form.
- **`ops.Tensor` objects are accepted back by every session method** (the Python adapter reads one as the handle it
  holds; it was refused as an int subclass).

### Arrays, texts and answers in every language

- **Array parameters keep their shape and element type.** An array given to a parameter (not the X and y data) reaches
  it with its own number of dimensions and element type, from every language (Go `ArrayOf`, Rust `Value::shaped`,
  C++ `Value::shaped`, Mojo `Value.shaped`, a Julia or MATLAB array of any rank, NumPy, R and Lean arrays as they are).
  A parameter that takes a vector or a matrix refuses an array of three or more dimensions with "<parameter> must
  have 1 or 2 dimensions, got <n>"; before, such an array was read as a matrix without a word. A parameter that takes
  a vector (a list of values) refuses an array of several rows and several columns with "<parameter> must be
  1-dimensional (a vector), got an array of shape (<rows>, <cols>)"; before, it was read flat. A single row or a single
  column is still read as its values.
- **The same text, sparse and id rules in every language.** A class label, a text array's value or the name of an
  estimator in a list may hold any character but NUL; a NUL is refused by the library in one wording in every language.
  (The name of a pipeline step that held the character U+001F was read as two names, or refused.) A mapping's text keys
  and the tensor names given to `Session.load_weights` may hold any character too. In MATLAB, a matrix of token ids
  given to a tokenizer's decode is read row by row, as in every other language; it was read column by column.
- **`Session.load_weights` takes the tensors themselves** in its (tensor, name) pairs in Python; it refused them and took
  their integer handles only.
- **`fitters_` of `CauseSpecificCoxFitter` is keyed by whole numbers in C++** (`std::map<std::int64_t, Estimator>`; was
  `double`), and in Python, Julia, MATLAB and Go a key keeps the type it has in the library: a text key that looks like a
  number stays a text. In R, `attribute(model, "fitters_")` is the named list of the fitted models.
- **Julia answers a bool array as an `Array{Bool}`** (was a `BitArray`), read once; a sparse answer in Julia and MATLAB
  is written straight into the language's own column form.
- **Mojo's `named_shaped(values, shape)` takes a list of the element type itself** (`List[Int32]`, `List[Float32]`, ...):
  its `dtype` argument over float64 values is gone.
- **In the C interface**, `mojolearn_sparse_write` writes a CSR or CSC matrix into arrays the caller owns, in the layout,
  index base and types the caller states. `mojolearn_estimator_get_param_items` takes a `flags` argument
  (`MOJOLEARN_LAYOUT_COLUMN_MAJOR`; the order was asked by a negated capacity) and ends each text, name and key by its
  NUL, as `mojolearn_estimator_param_names` does (they were joined by U+001F).

### Text features

- **Text vectorizers.** `feature_extraction.text.CountVectorizer`, `TfidfVectorizer`, `HashingVectorizer` and
  `TfidfTransformer`, and `feature_extraction.FeatureHasher` and `DictVectorizer`, with scikit-learn's parameters,
  defaults and fitted attributes. Documents are analyzed on every core: lowercasing (with the final sigma rule) and
  accent stripping on the tokenizers' Unicode tables, word, character or in-word character n-grams, the English stop
  list, `max_df`, `min_df` and `max_features`; the vocabulary is sorted as scikit-learn sorts it, so the columns are
  the same on every machine. The matrices are sparse (CSR). TF-IDF weights and row norms are computed in float32 in
  one fixed order, on the GPU in a GPU installation, with the same bits on every device.
- **`token_pattern` is a regular expression read as Python reads it.** Character classes, `\w \d \s \b`, groups,
  alternation and greedy or lazy quantifiers are matched exactly; a pattern outside that set is refused with a
  message, never approximated. `preprocessor`, `tokenizer` and a callable `analyzer` are refused (a Python function is
  never called).
- **Hashing.** `utils.murmurhash3_32` (MurmurHash3, 32-bit), the hash `FeatureHasher` and `HashingVectorizer` use, with
  scikit-learn's signed and unsigned answers.
- **Strings.** `feature_extraction.text.strip_accents_unicode`, `strip_accents_ascii` and `strip_tags`.

### Sparse, multi-task and robust linear models

- **Orthogonal matching pursuit.** `OrthogonalMatchingPursuit`, `OrthogonalMatchingPursuitCV` and the functions
  `linear_model.orthogonal_mp` and `linear_model.orthogonal_mp_gram` (with `return_path` and `return_n_iter`), with
  scikit-learn's parameters and attributes, on the pursuit `sparse_encode(algorithm='omp')` runs, which now also stops
  at a residual tolerance and records its path.
- **Multi-task models.** `MultiTaskLasso`, `MultiTaskElasticNet`, `MultiTaskLassoCV` and `MultiTaskElasticNetCV`: block
  coordinate descent with the group penalty, `sample_weight`, the duality-gap stop, and for the CV forms the alpha
  grid, a list of `l1_ratio` values, `mse_path_` and `alphas_`, with every (l1_ratio, fold) path run at once.
- **Robust regression.** `RANSACRegressor` (least squares on random subsets, scikit-learn's trial loop and stop rules,
  `inlier_mask_`, the refit's `coef_` and `intercept_`) and `TheilSenRegressor` (subset least squares and the spatial
  median by the modified Weiszfeld iteration, `breakdown_`). Their subsets are drawn from Mojolearn's counter-based
  streams, so a seed gives the same fit on every device; `random_state=None` is a fixed seed.
- All eight run on the CPU and the GPU, give the same bits on every vendor, and save to a file and load back.

### More estimators, selectors and fitted results

- **More meta-estimators of scikit-learn.** `OneVsOneClassifier` (with `partial_fit` and `decision_function`) and
  `OutputCodeClassifier` in `multiclass`; `ClassifierChain` and `RegressorChain` in `multioutput` (`cv` for
  cross-validated chain features, `chain_method`, `order='random'`); `SelfTrainingClassifier` in `semi_supervised`
  (the label -1 marks an unlabelled row); `FixedThresholdClassifier` and `TunedThresholdClassifierCV` in
  `model_selection`; `FrozenEstimator` in `frozen`. Each fits copies of its estimator through the core, on the CPU and
  on the GPU, saves and loads like the other meta-estimators, and takes scikit-learn's parameters with their
  defaults. The random code book and `order='random'` come from Mojolearn's own random stream.
- **`inspection.permutation_importance` and `inspection.partial_dependence`** over a fitted estimator: the shuffled
  columns and the grid points are scored in batched calls of the estimator's own predict.
- **Every feature selector of scikit-learn.** `feature_selection` adds `SelectPercentile`, `SelectFpr`, `SelectFdr`,
  `SelectFwe` and `GenericUnivariateSelect`, which score the columns as `SelectKBest` does and keep them by their own
  rule (`SelectFdr` by scikit-learn's Benjamini-Hochberg step-up cut), and
  `SelectFromModel`, `RFECV` and `SequentialFeatureSelector`, which select by a fitted estimator's importances, by
  recursive elimination with the count chosen by cross-validation, and by a greedy cross-validated search. The score
  function is named as text; each selector saves and loads as a model file.
- **`KalmanFilter.filter_update`**, pykalman's: one step of the filter from a filtered state and a new observation
  (None for a missing one), with its nine arguments in pykalman's order; the step is computed by the same code as
  `filter`.
- **`ETS` estimates its parameters once.** `predict` at any other horizon answers from the estimation of the first
  call. The damped trend of a seasonal or multiplicative-error model adds phi, phi^2, phi^3, ... at its steps, as the
  additive-error model without a season does (step 2 added phi a second time).
- **The Kalman filters' intermediate results.** `KalmanFilter.filter`, `ExtendedKalmanFilter.filter` and
  `UnscentedKalmanFilter.filter` take `return_innovations`, `return_gain`, `return_loglik_terms` and `return_predicted`
  and then also return statsmodels' `forecasts_error`, `forecasts_error_cov`, `kalman_gain`, `predicted_state`,
  `predicted_state_cov` and `llf_obs`, with the same bits on every device. `UnobservedComponents.fit` takes the same
  keywords and `return_smoothed_disturbance`, and its results then hold those, `resid` and
  `smoothed_state_disturbance`. A call that asks for none of them does no more work than before.
- **`FunctionTransformer`** applies one of Mojolearn's element functions to every value, as scikit-learn's does with
  a function: the one-argument functions of `mojolearn.special` (`'log1p'`, `'expm1'`, `'expit'`, `'erf'`, ...), the
  Session's one-argument element operations (`'log'`, `'exp'`, `'sqrt'`, `'tanh'`, `'abs'`, `'reciprocal'`,
  `'leaky_relu'`, `'clip'`, ...) and NumPy's `'square'`, `'absolute'` and `'rint'`:
  `FunctionTransformer(func='log1p', inverse_func='expm1')`. The function is given by its name; a Python callable is
  refused with a message saying so. `kw_args` / `inv_kw_args` pass a function's numeric parameters (`alpha`,
  `beta`, `min`, `max`, `exponent`). `check_inverse` warns as scikit-learn's does, and
  `feature_names_out='one-to-one'` gives `get_feature_names_out`.
- **`MissingIndicator`** marks the missing values of the columns that had one in fit (or of every column, with
  `features='all'`), with scikit-learn's `error_on_new`; it is the indicator `SimpleImputer(add_indicator=True)`
  appends.
- **`KernelCenterer`** centers a kernel matrix as scikit-learn's does: `K_fit_rows_`, `K_fit_all_`, and the centering
  `KernelPCA` applies to its kernel.
- **Residuals and fitted values of the forecasters.** `ARIMA`, `ExponentialSmoothing` and `ETS` have
  statsmodels' fitted values and residuals as `fittedvalues_` and `resid_`, and `GARCH` has arch's `resid_` and `std_resid_`. Each is
  made the first time you read it after a fit, by the model's own prediction or filter, and kept until the next fit;
  nothing is computed for a model whose results you never read.
- **The order search's trace.** `AutoARIMA.search(..., trace=True)` keeps the information criterion of every
  candidate order it tried, per series, as `trace_`.
- **Particle filter ancestry.** `ParticleFilter(store_history=True)` keeps every step's ancestor indices (`A_`) and
  the genealogy of the final particles (`B_`), as particles' `ParticleHistory` does.
- **Registration history.** `medimg.register_rigid` and `register_affine` take `return_history=True` and then also
  return `metric_history`, the metric of every step.
- **Generation scores.** `CausalLM.generate` takes Hugging Face's `output_scores`, `output_logits` and
  `return_dict_in_generate`, and then also returns each generated token's `scores` and `logits`. The scores of a
  sampled call are those the token was drawn from, after the temperature, top-k and top-p.
- **Out-of-bag score of the random survival forest.** `RandomSurvivalForest(oob_score=True)` sets scikit-survival's
  `oob_prediction_` (each sample's risk score averaged over the trees that left it out of their bootstrap sample) and
  `oob_score_` (their concordance index with the training data). The bootstrap samples are drawn again from the
  fit's seed after the fit; a forest fitted without `oob_score` does no extra work and keeps nothing for it.
- **Cox model residuals.** `CoxPHFitter.compute_residuals(X, durations, kind, ...)` returns lifelines' martingale,
  deviance, score, Schoenfeld, scaled Schoenfeld and delta-beta residuals of the training data, in lifelines' row
  order with each row's position in `X`, ties handled as the model was fitted, with strata, weights and entry times.

### More random draws

- **More NumPy Generator draws on `RandomStream`.** `beta`, `binomial`, `poisson`, `dirichlet`, `multivariate_normal`
  (`method='svd'`, `'eigh'` or `'cholesky'`, `check_valid` with NumPy's warning), `choice` (with `replace`, `p`, `axis`,
  `shuffle`), `standard_t` and `lognormal`, with NumPy's names, signatures, broadcasting of parameters of any number of
  dimensions and refusal words. Each draw gives the same values on the CPU and on Apple, NVIDIA and AMD GPUs for one
  seed; the stream is Mojolearn's own, so the values follow NumPy's distributions, not its numbers. Draws are float32;
  `binomial`'s `n` and `poisson`'s `lam` are at most 2**24; `choice` of an array of any number of dimensions returns
  its entries in the array's own element type, as NumPy does (integer, bool, float32 and float64 arrays), and tests
  that `p` sums to one within NumPy's tolerance for `p`'s element type. `choice`'s `axis` and `multivariate_normal`'s
  `tol` refuse a string, as NumPy does.
  The gamma, Poisson and Dirichlet sampling inside scVI's predictive counts, LatentDirichletAllocation's start, the
  hidden Markov models' random start, the Monte Carlo VaR's Student t scenarios and the t and Clayton copulas' samples
  now run the same samplers, so their draws change.

### Fixed by the first complete verify run

- **`GradientBoostingClassifier` over three or more classes takes the full Newton step in every leaf.** With no leaf
  regularization (its only setting, and `GradientBoosting(loss='MultiClass', l2_leaf_reg=0)`) a leaf's step was, for
  some leaves, the raw gradient.
- **`train_score_` and early stopping of the four scikit-learn boosting classes read scikit-learn's own losses**: the
  mean squared error (it was squared once more), half of it for `HistGradientBoostingRegressor`, the whole mean absolute
  error, and the weighted average of a fit with `sample_weight`, over the training rows and over the validation rows the
  fit sets aside.
- **`HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` take `fit(X_val=, y_val=,
  sample_weight_val=)`**: the validation loss is then the weighted average over the rows of `X_val`, as in scikit-learn.
  One number for `sample_weight_val` weighs every row of `X_val` alike.
  `X_val`, `y_val` and `sample_weight_val` are read in every language (some interfaces passed them as named values, which
  were ignored), and both classifiers, and `GradientBoostingClassifier` with `eval_set`, take held-out labels.
- **`GradientBoostingClassifier` and `GradientBoostingRegressor` with `subsample` below 1 fit a few rows**: a stage whose
  draw takes every row holds the out-of-bag loss of the stage before it; the fit was refused.
- **An out-of-range `ccp_alpha`, `min_impurity_decrease`, `min_weight_fraction_leaf` or `validation_fraction` of the
  boosting classes is refused at `fit`**, in scikit-learn's words, not at construction.
- **`ExtraTreesRegressor` and `DecisionTreeRegressor(splitter='random')` stop at a node whose rows hold one target**, as
  scikit-learn does; such nodes were split on, so `tree_`, `apply` and `get_n_leaves` showed more nodes.
- **Model files** of the decision trees, random forests and extra trees now hold each node's moments and each
  tree's feature importances, so a loaded model answers `tree_` and its `estimators_` answer what the fitted ones
  did; the gradient-boosting file holds `train_score_`, `max_features_` and the out-of-bag curve
  (`oob_improvement_`, `oob_scores_`, `oob_score_`); the `GaussianMixture` file holds `lower_bounds_`; a `KMeans`
  fitted with an array `init` loads again, with that array as its `init` (it was refused). A loaded
  `IsolationForest` answers `estimators_features_` and `estimators_samples_`, and a loaded
  `AgglomerativeClustering` answers `children_`, `distances_`, `n_connected_components_` and `linkage_matrix_`, as
  the fitted models do (their files now hold the fit's row count and the merge tree).
- **`RFECV` and `SequentialFeatureSelector`** construct and fit again (both were refused), and `fit_transform` of
  them and of `SelectFromModel` is answered (it was refused before the fit); `FrozenEstimator` of a
  `LogisticRegression` is made again (it was refused), and it takes a fitted `LinearSVC` or recurrent classifier; a
  fitted estimator that cannot be copied is refused by its name. `fit_transform` of a `ColumnTransformer` whose columns
  are given by name is answered.
- **`Session.slice`, `index_select`, `roll`, `tile` and `repeat_interleave`** of a tensor of one axis answer one axis
  (they answered `(1, n)`), and `Session.einsum` answers one axis, or none for a single number, as torch does.
- **`Session.grad_tensor`** answers after every backward (it was refused without `create_graph=True`): a copy, which a
  later backward does not change. **`Program.save`** of a program that refuses the made-up inputs of its verification
  report says so and names `verify=False`; the program file is written.
- **`KernelDensity(bandwidth='scott' / 'silverman')`** is made again (it was refused at construction);
  **`RandomStream.choice(..., p=...)`** reads `p` (every call with `p` was refused "a and p must have same size");
  **`IncrementalPCA.get_covariance` / `get_precision`** are sized by the library; `OneVsRestClassifier`,
  `OneVsOneClassifier` and the multi-output wrappers over `GaussianNB` take `partial_fit` again.
- **`Lasso` / `ElasticNet` `dual_gap_`** on the CPU is the duality gap (it was 0.0); **`SVR` / `SVC` `fit_status_`**
  of a loaded model is the fitted one's; **`linalg.lstsq`** keeps the sign of a small kept singular value's
  solution on its TSQR route; **`ndimage.zoom` / `affine_transform`** of a float64 input answer every element (only
  the first was right); `ndimage.binary_fill_holes` refuses `axes` other than None in its own words.
- **`Sequential.train_step`** with `compile(ignore_index=...)` and a class `weight` leaves the ignored targets out
  (a step holding one was refused). `digest_` of a multi-output decision tree is answered (it raised).
- **`tree_`** of a `DecisionTreeClassifier` or `DecisionTreeRegressor` fitted on several outputs is answered (it was
  refused): `value` holds each output's class fractions in turn (a regressor's mean per target), and `impurity` is the
  mean over the outputs, as scikit-learn's, for a classifier and for a regressor, alone or as a forest's
  `estimators_[i].tree_`, fitted or loaded from its model file.
- **`AgglomerativeClustering(linkage='single').children_`** (and `linkage_tree`'s) puts each merge's two children in
  scikit-learn's order for the euclidean and manhattan metrics without a connectivity matrix, whether or not
  `compute_distances` or `distance_threshold` is given (the two cases had two other orders); merges at equal distances
  come in scikit-learn's order too, and with `compute_distances=True` or a `distance_threshold` also where several
  minimum spanning trees tie. A fit without a connectivity matrix answers `n_connected_components_` 1, for every
  linkage (it answered the number of rows).
- **`GaussianProcessRegressor(alpha=...)`** takes any finite non-negative `alpha` on the CPU as on the GPUs (a value
  other than 0 or 2^-20 was refused there).
- **`predict_log_proba`** of `RFE`, `RFECV`, `Pipeline` and the searches is the final estimator's own
  `predict_log_proba` where its class has one, as scikit-learn's (`RFE(LinearDiscriminantAnalysis())` answered -inf
  where a probability rounds to 0), for a `Pipeline` whose steps run on the GPU as on the CPU.
- **`adapters.single_cell.run`** writes a step's fitted attributes (`pp.pca`'s `varm['PCs']` and `uns['pca']`) and the
  second sparse output of a step (`pp.neighbors`' `obsp['connectivities']`); both steps were refused.
- **A loaded search or `RFECV` scores by its own `scoring`**: the model file keeps the fitted scorer, so `score` of a
  loaded `GridSearchCV(scoring='neg_mean_absolute_error')` is what the fitted one's was (it was the best estimator's
  own score), and a loaded `RFECV` over a decision tree scores (it was refused).
- **`estimators_[i].tree_.impurity`** of a forest is by the forest's `criterion`: the entropy for
  `criterion='entropy'` (it was the gini index), and answered for a regressor's trees (it was refused).
- **`load_state_dict` of a learning-rate schedule** takes the state's settings (`gamma`, `step_size`, `T_max`, ...), as
  PyTorch's (a state of other settings was refused); `ConstantWithWarmupLR` takes `set_params`. An empty
  `Sequential()` answers `state_dict()` and `parameters()` with no entries, as PyTorch's.
- **`survival.survival_along_path`** writes its two answers subjects x times, the shape it states (the values were in
  times x subjects order).
- Bits change on every device together for the lanes these touch; their references are recorded at the release.

## 0.9.1 (published 2026-12-19)

### Every language, one library

- **One core library behind a C interface.** Every estimator and function runs in one library written in Mojo,
  `libmojolearn_core`, reached through a plain C header (`src/capi/mojolearn_core.h`): 443 estimators and 559 functions,
  with their parameters, defaults, methods, fitted attributes and error messages described by the library itself
  (`capi/mojolearn_api.json`).
- **Packages for C, C++, R, Rust, Go, Julia, Mojo, MATLAB and GNU Octave, and Python over C.** Each is generated
  from that description, so names, defaults and errors are the same in every language; arrays are passed as the
  language holds them (row- or column-major, float32, float64, int32 or int64), labels may be numbers or text, and
  a model file saved in one language loads in another. One library per device and numeric mode:
  `libmojolearn_core` for the CPU, `libmojolearn_core_<target>_identical` and `_fast` for a GPU. On NVIDIA,
  `libmojolearn_core_sm_80_fast` is the `fast` library of every GPU of compute capability 8.0 or newer, and the
  native `libmojolearn_core_sm_89_identical` serves `identical` on sm_89 beside the portable sm_80 one; the Linux
  libraries ship stripped of their unneeded symbols.
- **Verify from any language.** The verifier is part of the core library: `verify_lanes`, `verify_tamper_test`,
  `verify_cross_check`, `verify_compare`, `verify_model`, `verify_recipe` and the other verify commands are
  functions of every package, with the command line's exit codes and evidence documents.
- **Help text for every method**: what it does, its parameters, what it returns and its limits, in every language.

### Models you build

- **Composition in every language.** Sessions and captured programs, `Sequential` and its layers, the optimizers
  (`SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Adamax`, `NAdam`, `Lion`, `Adafactor`, `LAMB`) and parameter
  groups, the learning-rate schedules, and the transformer and Mamba blocks with their decode sessions are classes of
  the core library. Meta-estimators take estimators of your language as parameters.
- **Recipes.** A JSON recipe names a model (an estimator, or a `Sequential`'s layers and compile options) and its
  data; `verify_recipe` fits it from scratch in any language and compares it with another machine's record.
- **Language models and tokenizers** (`CausalLM`, generation streams and checkpoints, `Tokenizer`, `BpeTokenizer`,
  BPE vocabulary training, tokenized corpora) in every language.

### Estimators

- **Forests grow best-first.** `max_leaf_nodes` of the random forest and extra-trees classifiers and regressors limits a
  tree's leaves, splitting the node that most reduces impurity first.
- **Multi-output forests.** A forest fits a `y` with several columns, on the CPU and on the GPU.
- **`BayesianGaussianMixture.sample`**, and `GaussianMixture.sample` for every fitted model, draw new rows and the component
  each came from.
- **Recommendations for many users in one call.** `AlternatingLeastSquares.recommend` and `similar_items` take an array, a
  list or a tuple of ids and answer one row per id; `filter_items` leaves items out.
- **`apply` of the trees and forests answers int64 leaf positions**, of shape (n,) for one tree and (n, n_estimators) for a
  forest.
- **Attention and resizing as in torch.** `multi_head_attention` takes an `attn_mask`, `is_causal` and `key_lengths` together
  and cross-attention with its own key and value sizes; `interpolate` has every mode of torch's, 'nearest' of (N, C, D, H, W)
  included; `pad` has 'circular'.

### Reproducible randomness

- **`random_state` takes a `RandomStream`.** `random_state=RandomStream(42)` gives different splits, fits and samples in a
  reproducible sequence, the same on the CPU and on Apple, NVIDIA and AMD GPUs and in every language. `None` and integers
  mean what they did. Inside a search, a cross-validation function or a meta-estimator (OneVsRest, MultiOutput,
  calibration, stacking, voting, RFE, a Pipeline's steps, at any depth) every fit draws its own seed, as scikit-learn's
  clones do from a shared generator; the result does not depend on the number of workers or devices, and threads may
  share one stream. Bagging and AdaBoost set their members' seeds from their own `random_state`, as scikit-learn does.

### Data

- **Sparse input.** CSR, CSC and COO matrices (float32, float64, int32 or int64 values; 0- or 1-based indices; pattern
  matrices) go to the estimators that take them as they are: PCA, TruncatedSVD, the naive Bayes count models, the
  single-cell steps, spectral and diffusion embeddings on a precomputed affinity, UMAP on a precomputed graph, the
  graph clusterings and AgglomerativeClustering's connectivity. Element-wise single-cell steps return a sparse matrix
  of the same structure.
- **Sparse input to functions, and `fit_transform` of a sparse matrix.** `neighbors_graph`, `shared_neighbors_graph`,
  `spatial_autocorr` and the other functions that take a sparse matrix or graph read its shape from the matrix itself.
  `fit_transform` of a sparse X returns the same sparse matrix `transform` does, in one call, in every language.
  `UMAP().fit_transform(None, graph=G)` lays out a stored graph.
- **Label arrays of any integer width.** A function's labels (the groups of `rank_genes_groups`, the clusters of
  `nhood_enrichment` or `ripley`) may be int8, uint8, int16, uint16, uint32, uint64 or bool as well as int32, int64
  and text, so a pandas categorical's codes pass as they are held.
- **Medical image formats in the core.** NIfTI, Analyze, FreeSurfer MGH / MGZ and Philips PAR/REC volumes, and DICOM
  series uncompressed or compressed with RLE Lossless, JPEG Baseline, JPEG Extended, JPEG Lossless or JPEG-LS, are
  read; label maps are written as NIfTI, Analyze, MGH or a derived DICOM series aligned with the scan.

### Tokenizers

- **Every Hugging Face `tokenizer.json` loads.** `Tokenizer.from_pretrained` runs the file's own steps, in any order the
  format allows: every normalizer, pre-tokenizer, post-processor and decoder, and the BPE, WordPiece, Unigram and
  WordLevel models with their options, `Split` and `Replace` with regular expressions included. The ids and the decoded
  text are those of Hugging Face's library, checked on 31 public files, among them GPT-2, Llama 2 and 3.2, Mistral,
  Gemma 2, Qwen3, DeepSeek-V3, Phi-3, CLIP, Whisper, BERT, T5 and XLM-RoBERTa.
- **BPE vocabularies are trained in parallel**, across the CPU's cores or on the GPU, with the same vocabulary either way.
- **`encode_batch` and `decode_batch`** share a batch among the processor's cores.
- **Very long words** no longer stall an encode or a training run.

### Fixed

- **Labels per time step with `lengths`.** The recurrent classifiers take a label for every step of sequences of
  different lengths, in `fit`, `partial_fit` and `score`, and never read a padded step's label.
- **Forest regressors with bootstrap.** `RandomForestRegressor` and `ExtraTreesRegressor` keep their sums in range when one
  target is far larger than the rest.
- **Masks and factorizations go back in.** `write_mask`, `write_nifti` and `write_dicom` take the image `read_image`
  returned, and `lu_solve` takes what `lu_factor` returned, in every language.
- **Positions count from 1 in R, Julia and MATLAB**, gene positions of `spatial_autocorr` included.
- **Damaged files are refused, never read past their end.** Saved models, checkpoints, safetensors, ONNX, XGBoost, LightGBM
  and CatBoost models, tokenizers, medical images, HDF5 and the arrays a caller passes have every size, offset and stored
  index checked when they are loaded. A damaged or hostile file gives an error. There is no limit on a model's size.
- **Shapes given as plain numbers.** `Sequential(input_shape=(3, 1))`, `reshape((2, 8))` and `permute((1, 0))` take a tuple or a
  list of ints in Python, as they took a NumPy array.
- **Apple GPUs.** Graph and spectral layers, `float16` models, training with `grad_scaler=True`, forests with several
  outputs, and a `Pipeline` of a scaler and a linear model give the same results as on the CPU and on other GPUs.
- **One missing value.** In `identical` mode every NaN in a result, a saved model or a digest has the same bits on every device.
- **The byte language model's loss** leaves ignored targets out of its mean on a GPU, as on the CPU.
- **`fast` on NVIDIA.** `Nystroem` gives a correct embedding when its basis is rank-deficient, and convolutions run on a
  machine without cuDNN. The sparse eigen-solver behind spectral embedding, the UMAP spectral start and diffusion maps
  reaches its tolerance, and the Frank copula keeps full precision at a very small `theta`.
- **`fast` UMAP.** A dense input and the same data as a sparse matrix follow the same optimizer.

### Devices and modes

- **`fast` training on device arrays.** Device-resident optimizer parameters, training primitives on device arrays,
  residual dropout, MLP inference sessions and byte-level language-model training run in `fast` on every GPU.
- **Smaller wheels.** The NVIDIA and Apple `fast` libraries ship compressed and are unpacked the first time a `fast`
  library is loaded, or ahead of time with `mojolearn unpack-fast` ([Install](docs-site/install.md#the-fast-libraries)).
- **One name per feature; `device=` chooses the CPU or a GPU.** The CPU-only second names that 0.9.0 shipped are
  gone, and the ordinary names now run on the CPU and on a GPU with the same answers:

  | 0.9.0 | Write now |
  |---|---|
  | `host_model(path)` | `load_model(path, device="cpu")` |
  | `host_predict(path, X)` | `load_model(path, device="cpu").predict(X)` |
  | `host_predict_proba(path, X)` | `load_model(path, device="cpu").predict_proba(X)` |
  | `HostForest.from_file(path)` | `load_model(path, device="cpu")` |
  | `HostForest(estimator="RandomForestRegressor", offsets=..., ...)` | `RandomForestRegressor.from_arrays(offsets=..., ..., device="cpu")` (also `RandomForestClassifier`, `ExtraTreesClassifier`, `ExtraTreesRegressor`) |
  | `HostGBDT(loss=..., text=..., ...)` | `GradientBoosting.from_text(loss=..., text=..., ..., device="cpu")` |
  | `HostGBDT.from_file(path)` | `load_model(path, device="cpu")` |
  | `HostStandardScaler(copy=..., with_mean=..., with_std=...)` | `StandardScaler(copy=..., with_mean=..., with_std=..., device="cpu", numeric_mode="identical")` |
  | `HostMinMaxScaler(feature_range=..., copy=..., clip=...)` | `MinMaxScaler(feature_range=..., copy=..., clip=..., device="cpu", numeric_mode="identical")` |
  | `LanguageModelInference(parameters, shape=...)` | `SmallByteLanguageModelTrainer.for_inference(parameters, shape=..., device="cpu")` |
  | `LanguageModelInference.from_checkpoint(path)` | `SmallByteLanguageModelTrainer.for_inference_from_checkpoint(path, device="cpu")` |
  | `LanguageModelInference.loss(ids)` | `evaluate(ids)` |

  `device="gpu"` (or no `device`, on a GPU install) runs the same model on the GPU. `HostForest(device=...)` used
  to run on the CPU whatever it was given; now `device` is obeyed. Forests and `GradientBoosting` have `n_trees` and
  `model_sha256`, and `GradientBoosting` has `approx_dim_` and `n_classes_` (what `HostGBDT` had); a model made by
  `from_text` has no `feature_importances_`, as `HostGBDT` had none. A model saved from `HostStandardScaler` or
  `HostMinMaxScaler` loads with `load_model` as `StandardScaler` or `MinMaxScaler` on the CPU. `digest_` of a
  fitted model that holds a missing or None setting differs from 0.9.0; the model and its predictions are the same. The language model's `threaded` and `threads` are set when it is made:
  `LanguageModelInference.logits(ids, threaded=False, threads=2)` becomes
  `SmallByteLanguageModelTrainer.for_inference(parameters, shape=..., threaded=False, threads=2).logits(ids)`; they
  choose CPU threads only, so on a GPU they stay at their defaults. `LanguageModelTrainer` is the same class as
  `SmallByteLanguageModelTrainer` and has the same `for_inference` constructors.

### Also new since 0.9.0

- **New modules.** `mojolearn.geostat` (variograms and kriging) and `mojolearn.randstreams`, compiled like the rest of
  the library and run on the CPU and on Apple, NVIDIA and AMD GPUs.
- **`fast` takes its own kernels on NVIDIA and AMD.** One-pass attention, the Mamba-2 scan and its backward, the
  embedding gradient, robust covariance, Lanczos, the SVM solvers, ranking, multiclass boosting, DART, forest binning
  and the small statistical solvers run their own `fast` forms. `identical` is unchanged by them.
- **GradientBoosting fits one column.** A fit on an X with exactly one column raised on the CPU package; it fits again.
- **Saved models in any memory layout.** IsolationForest, KernelDensity, SVR, SVC, PCA and TruncatedSVD score the same
  rows when a fitted array is in Fortran order or strided (they misread such arrays before); CategoricalNB reads
  `n_categories_` of any integer type; forest and gradient-boosting models restored from saved state check their array
  sizes and types and refuse a mismatch by name.
- **MinCovDet and EllipticEnvelope** answer every query after a fit on one feature.
- **GRU, LSTM and RNN** refuse a target whose length differs from the number of sequences, and an X with no samples or
  no time steps, in every call.
- **`verify` ships one copy of each reference** and a ledger of the release's identity records, and refuses a
  reference that does not match it.
- **Bits change.** Results differ in bits from 0.9.0 for many methods; they are the same across vendors within 0.9.1.
- **Generation checkpoints of 0.9.0 are refused**, with a message naming the older version: sampling follows one policy
  now, so a resumed stream would not continue with the tokens it started with. Start the generation again.

## 0.9.0 (published 2026-11-28)

0.9.0 is a large release: the public calls run in compiled Mojo from argument checks to results, `fast` has its own kernels on every GPU vendor, `verify` is rebuilt, and new families cover statistics, survival analysis, pharmacometrics, single-cell and spatial omics, chemistry, credit scorecards, signals and images.

- **Python only at the boundary.** Every public method hands its arguments to compiled Mojo in one call and gets its result back the same way. Argument checks, fitted-state checks, data preparation, training loops and output processing run natively on every vendor and on the CPU. Python callbacks, custom trainers and other Python hooks are refused by name before a call starts, with the native alternative named in the error.
- **`fast` and `identical`.** `fast` loads its own kernels on Apple, NVIDIA and AMD GPUs for gradient boosting, random forests and extra trees, the classical families and the neural blocks, with no repeatability promise ([SUPPORT_MATRIX.md](SUPPORT_MATRIX.md#numeric-modes)). On NVIDIA and AMD the byte-level language model and `CausalLM` run `identical` only, and a request for `fast` there is refused by name. `device="cpu"` runs `identical`; on a CPU-only Linux installation `fast` runs the identical kernels. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
- **Statistics and survival analysis.** `mannwhitneyu`, `ranksums`, `wilcoxon`, `ttest_ind`, `ttest_rel`, `ttest_1samp` and `ks_2samp` with SciPy's names, parameters and results, including permutation and Monte Carlo p-values (`PermutationMethod`, `MonteCarloMethod`); `false_discovery_control`, `multipletests` and `rankdata`; `logistic_inference` for a fitted `LogisticRegression`, with statsmodels' attributes. `KaplanMeierFitter`, `logrank_test`, `multivariate_logrank_test` and `CoxPHFitter` follow lifelines; `concordance_index_censored`, `concordance_index_ipcw`, `cumulative_dynamic_auc`, `brier_score` and `integrated_brier_score` follow scikit-survival.
- **Pharmacometrics.** `mojolearn.pharmacometrics`: `NonlinearMixedEffects` fits population pharmacokinetic models by FO, FOCE, FOCEI or SAEM from NONMEM-style records, and is built from a NONMEM control stream by `from_nmtran` (`read_nmtran` reads one); `simulate` runs dosing records through compartment models, linear systems and nonlinear ODE models; `vpc` and `npde` compute visual predictive checks and normalised prediction distribution errors; `expm` and `expm_multiply` are the matrix exponentials.
- **Single-cell and spatial omics.** `Scrublet` doublet detection, the `SCVI` model of scvi-tools, `PhenoGraph`, `PAGA`, diffusion pseudotime (`manifold.diffusion_pseudotime`), `FlowSOM` and `SelfOrganizingMap`, `ArcsinhTransformer`, and Squidpy's spatial statistics (`spatial_neighbors`, `spatial_autocorr`, `ripley`, `nhood_enrichment`, `co_occurrence`), with Scanpy- and Squidpy-named functions in the AnnData front-end.
- **Chemistry and credit risk.** Fingerprint similarity (`tanimoto_similarity`, `minmax_similarity`, `fingerprint_distances`, `fingerprint_radius_neighbors_graph`) and the Gaussian process kernels `TanimotoKernel` and `MinMaxKernel`; weight-of-evidence binning and scorecards as optbinning (`woe_binning`, `woe_transform`, `select_features_by_iv`, `scorecard_points`, `scorecard_score`, `population_stability_index`, `characteristic_stability_index`, `scorecard_ks`).
- **Signals, images and volumes.** `mojolearn.fft` with numpy.fft's names and the real spherical harmonic transforms; `mojolearn.image` resizing, zooming, spline interpolation and resampling to a voxel spacing; the layers `Conv3d`, `ConvTranspose2d`, `ConvTranspose3d`, `Upsample` and `AFNO2D`; `UNet` for 2-D and 3-D segmentation with the Dice losses; the `medimage` extra reads and writes NIfTI and DICOM.
- **Imported tree models.** `ImportedTreeModel` predicts XGBoost (gbtree, dart) and LightGBM models from their saved files, with the source library's splits and margins, and `TreeExplainer` explains them.
- **Radius neighbors.** `RadiusNeighborsClassifier` and `RadiusNeighborsRegressor`, as scikit-learn's.
- **Parameters as the reference libraries name them.** New and changed estimators take the parameter names, defaults and positional order of the library they follow, return its attributes, and refuse an unsupported parameter by name instead of ignoring it. `GradientBoosting` keeps `n_estimators` and `bootstrap_type` as given (`None` stays `None`) and resolves them at `fit`.
- **Toolchain.** Built with Mojo 1.2 and MAX 26.7.0.
- **Removed: the registered PyTorch training operator.** `torch.ops.mojolearn.train` and `mojolearn.adapters.torch` are removed; importing the module raises an `ImportError` that names the replacement. Train with `mojolearn.Sequential(...).compile(...).fit(x, y)` and continue a fit with `fit(..., resume=True)`; run an exported model on PyTorch tensors with `mojolearn.import_model(path).run_torch(...)`. The `torch` extra installs PyTorch for `run_torch` with no upper version bound.
- **MAX data through a converter; the MAX training operations are removed.** The MAX custom operations `mojolearn_train` and `mojolearn_train_resume` and the `max` extra are removed. `mojolearn.adapters.max` now converts MAX data: `to_array(buffer)` hands a `max.driver.Buffer` (or a MAX `Tensor`) to any Mojolearn call without a copy when it is in host memory, and `to_buffer(result)` returns a result as a `max.driver.Buffer` over the same memory. Train with `mojolearn.Sequential(...).compile(...).fit(x, y)` and continue a fit with `fit(..., resume=True)`. The module needs MAX (`pip install max`).
- **Python 3.10.** Calls that crashed or raised the wrong error type on Python 3.10 work there as on later versions.
- **Bits change.** Results of this version differ in bits from 0.8.66 for many methods; they are the same across vendors within 0.9.0.
- **`verify` names its profiles.** `python -m mojolearn verify --classic` runs every classical training and inference lane and the bundled saved models on every fixture, `--neural` runs every neural training, backward and optimizer lane on every fixture, and `--all` now runs both in one process with one report and one exit status (it used to run the classical lanes only). `--neural-training`, `--full`, `--training` and `--inference` are removed: use `--neural`, `--classic`, `--no-models` and `--models-only`. Bare `verify` and `--quick` are unchanged (the classical lanes on the base fixture).
- **`fixed15_v1` is the inference default of the transformer models.** `mojolearn.models.CausalLM` and `ParallelCausalLM` loaded without `numeric_profile` now compute the projections, the output head and the attention scores with 15-bit integer codes and exact integer sums, on every vendor and on the CPU; the attention context, norms, softmax and residuals stay float32. Their outputs change bits against earlier versions for every call that names no profile. On SmolLM2-360M held-out perplexity changed by +0.0006% (enwik8) and +0.0033% (pile_github) against `fp32_v1`; a 512-token prefill takes 0.34 to 0.68 of `fp32_v1`'s time on NVIDIA and 0.85 to 0.89 on AMD. On Apple it takes 3.4 to 3.65 times as long, and the first model that uses it there raises a `NumericProfileSpeedWarning`. `numeric_profile="fp32_v1"`, `mojolearn.set_numeric_profile("fp32_v1")` or `MOJOLEARN_NUMERIC_PROFILE=fp32_v1` restores float32 products. Training, the Mamba models and a bare `TransformerBlock` stay `fp32_v1`.
- **Each product's number format can be set on its own.** `numeric_profile` also takes a dict over a preset, such as `{"preset": "fixed15_v1", "lm_head": "fp32_v1"}`, with the parts `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `lm_head`, `attn_scores` and `attn_context` (`fp32_v1` only). An unknown part, a part the model does not have or a format a part cannot use is refused by name. `model.numeric_profile` and saved states hold the canonical form: the preset name, or a dict with only the overrides that differ from it.
- **Trees.** Fitting a RandomForest or DecisionTree with more `n_bins` than training rows no longer raises a `UserWarning` (it fired in every nested fit, such as AdaBoost and bagging members); the bins are still limited to the number of rows.
- **One NVIDIA package.** `mojolearn-nvidia` carries both the native kernels for sm_89 and the PTX build for every NVIDIA GPU of compute capability 8.0 or newer; the separate `mojolearn-nvidia-ptx` package is no longer published. An environment that has `mojolearn-nvidia-ptx` from an earlier release can remove it and reinstall the NVIDIA package once: `pip uninstall -y mojolearn-nvidia-ptx && pip install --force-reinstall --no-deps "mojolearn-nvidia==<version>"`.
- **Convolutional and graph layers, Adafactor and LAMB.** `Conv1d`, `Conv2d`, the max, average and adaptive pooling layers, `BatchNorm1d`, `BatchNorm2d`, `Dropout2d`, `BasicBlock`, `CNNClassifier`, `GCNConv`, `SAGEConv` and the `Adafactor` and `LAMB` optimizers are documented public API, each with its own `verify` lanes on the CPU and the GPU.
- **float64 inputs.** A float64 array passed to a public call is converted to float32 once at the entry, rounding to nearest even, the same way on every vendor and on the CPU. NaN and infinities are kept as float32 NaN and infinities. A finite value too large for float32 raises a `ValueError` that names the column.

## 0.8.66 (published 2026-11-05)

- **Classifiers on pandas 3 with pyarrow.** Feature names are read from Arrow-backed string columns (`string[pyarrow]`, `ArrowDtype`), which used to refuse with a storage error.
- **Sequence programs on Apple.** Tape programs, program save/load and ONNX import connect their native executor once per process. On a Mac with both numeric tiers installed the second tier used to refuse with "captured program connection is already registered".
- **Public attributes.** `estimators_` of bagging estimators reads through the compiled tree owner.
- **Constructors.** Native-public constructors reset `numeric_mode` the same way on a repeated `__init__`.
- **Verification.** The reference table is recorded once per column and reused for unchanged lanes on every platform; nothing is re-verified after it is green.

## 0.8.65 (published 2026-11-04)

- **ARIMA on the CPU.** Parameter extraction after a fit keeps its native input buffers alive, so it no longer crashes.
- **Byte-level language models.** Ragged token copies keep their source buffers alive through the padded copy.
- **Multi-GPU training.** Every estimator reads its device plan once at the entry and passes it down; shard code lives in per-family multi-GPU modules. Single-device results are unchanged on Apple, NVIDIA and AMD. Depthwise GBDT level histograms shard across devices again.

## 0.8.64 (published 2026-11-01)

- **RandomForest notices.** Fit notices (n_bins clamped to the sample count, max_samples ignored without bootstrap, partial out-of-bag scores) are raised as `UserWarning`s instead of being printed to standard output.
- **Verification.** `python -m mojolearn verify --self-test --json` writes only JSON to standard output.

## 0.8.63 (published 2026-10-30)

- **Model selection.** `StratifiedGroupKFold` accumulates in FP64 with a pinned operation order on every backend, so its folds are identical on Apple, NVIDIA, AMD and the CPU.
- **Native buffer lifetimes.** Inputs and outputs stay alive through every native write in CNN backward, MoE backward, Prophet fit and predict, AutoARIMA selection and parameter extraction, byte-level language-model ragged token copies, CAGRA filtered search, radius neighbors, `SkewedChi2Sampler`, `NearestCentroid`, Samba moments and tree label outputs. These fix intermittent wrong results and crashes.
- **Multi-GPU training.** Rank threads no longer share one pinned staging buffer and scratch pool, which made two-GPU MLP training diverge.
- **IVF-PQ on the CPU.** Output addresses are taken while holding the GIL.
- **Native execution.** Retain operation plans, metadata and private workspaces across supported neural, model-selection and metrics operations, reducing repeated setup, allocation and copying.
- **Language-model generation.** Keep greedy/EOS KV state resident within reads, preserve failure progress and existing behavior when caches alias. Sampling KV upload reuse is available as a default-off experiment.
- **Public API behavior.** Simplify manifold class setup and preserve native tensor iteration errors in SmallMLP instead of replacing them with a generic input refusal.
- **Regression and verification evidence.** Separate API contract regressions from numerical identity checks, and retain installed verifier observations and their provenance for reference-table admission without repeating completed computations.

## 0.8.62 (published 2026-10-27)

- **Decision trees.** `DecisionTreeClassifier` and `DecisionTreeRegressor` accept and forward the documented `numeric_mode` constructor parameter. Compiled kernels are unchanged.

## 0.8.61 (published 2026-10-27)

- **NVIDIA PTX installations.** A standalone PTX GPU package is detected and selected automatically.
- **Gaussian mixtures.** Missing optional native state preserves the original attribute error, and loaded models initialize their default solver state correctly.
- **Tokenizer identity.** Tokenizer fingerprints use the compiled Unicode table version rather than the host Python version when normalization is disabled.
- **Imported graphs.** Absolute value produces canonical NaN bits consistently on Apple, NVIDIA and AMD.

## 0.8.60 (published 2026-10-26)

- **Sharded forests.** A fresh process can fit a sharded forest directly from NumPy arrays, whether NumPy is imported before or after mojolearn.
- **Split-wheel verification.** Distributed verification checks each native GPU payload against the installed package that owns it, including the NVIDIA PTX package.
- **Verifier evidence.** Additional fault-injection proofs cover the expanded native verification lanes. Two-GPU checks on NVIDIA and AMD retain placement, consumed results and negative controls, with matching cross-vendor results.

## 0.8.59 (published 2026-10-26)

- **Native parameter setup and arrays.** Estimator constructors and more `Array` operations enter compiled bindings directly. Nested parameter updates retain their validation and object lifetimes.
- **NVIDIA builds.** Embedded PTX extraction starts at the compiler's module header, fixing an assembler crash caused by preceding binary data.
- **AMD framework loading.** The library and its PyTorch adapter share one HIP runtime when loaded together.
- **Neighbor queries.** Invalid saved IVF indexes report the original validation error through the public query methods.
- **Verification and builds.** Expanded identity coverage includes parameter updates, tree models, neighbors, isotonic regression and neural decoding. Smaller compilation groups and retained build receipts allow unchanged groups to be reused.

## 0.8.58 (published 2026-10-26)

- **Extras on Linux.** `pip install "mojolearn[verify]"`, `"mojolearn[torch]"` and `"mojolearn[max]"` install their
  dependencies again: the Linux `mojolearn` package forwards each extra to `mojolearn-core`. With 0.8.57 on Linux,
  `python -m mojolearn verify` needed `pip install "mojolearn-core[verify]"`.
- **Native `set_params`.** `set_params` on the remaining estimators, clustering, decomposition, neighbors, kernel and
  sequence models runs as one native call, like the rest of the public API; nested estimator parameters are set on
  their native owners.
- **Verification.** `python -m mojolearn verify` covers `set_params` and the native parameter readers.

## 0.8.57 (published 2026-10-26)

0.8.56 was never published; its changes ship in this release.

- **Import a PyTorch module directly.** `mojolearn.import_model(model, example_inputs=torch.zeros(8, 3, 32, 32))`
  takes a `torch.nn.Module`, exports it to ONNX in this process and imports it; `shapes=` alone also works for
  float32 inputs. An export failure raises `UnsupportedModel` with PyTorch's message. `import_model` also takes an
  in-memory `onnx.ModelProto`. ONNX files import as before.
- **PyTorch and MAX run whole models only.** The adapters are `torch.compile(model, backend="mojolearn")`,
  `mojolearn.import_model`, `torch.ops.mojolearn.train` and the MAX `mojolearn_train` and `mojolearn_train_resume`
  operations. The undocumented one-operation-per-call entry points are removed, so no framework arithmetic runs
  between mojolearn operations.
- **Same bits everywhere.** In `identical` mode, mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. This
  release keeps that contract for every changed method; `fast` remains Apple only.
- **Native runtime.** Public methods across the classical estimators, preprocessing, decomposition, neighbors, manifold
  learning, metrics, model selection, `Sequential` and the optimizers now run as one native call that validates,
  prepares, computes and returns the result. Kernels import no Python, and the binding shells only convert arguments.
  Results are unchanged. `PCA.fit` and `PCA.fit_transform` cover every solver, including
  `n_components="mle"`, a variance fraction and `svd_solver="randomized"`.
- **Saved models.** Prediction from a saved model on the CPU runs natively, and `HostLinearRegression` and `HostRidge`
  fit on the CPU binaries again with weighted, no-intercept and one-column fits; `fit`, `predict`, `score`, `save`,
  `load` and `model_sha256` match the public classes run with `MOJOLEARN_VENDOR=cpu`.
- **Training.** `Sequential` supports dropout (`.dropout(rate)`), `validation_data=(X, y)` and `restore_best_weights`,
  with `validation_loss_curve_`, `best_epoch_` and `epochs_run_`. `Program.fit` trains a captured graph in one native
  call with the `mse`, `mae`, `huber`, `bce_with_logits` and `cross_entropy` losses or a captured scalar loss.
  `Session.run` and `Program.run` take `dynamic_shapes=True`, and `layer_norm` supports second derivatives.
- **PyTorch and MAX adapters.** `torch.compile(model, backend="mojolearn")` runs every operation of a PyTorch model
  as one mojolearn program (`import mojolearn.adapters.torch` registers the backend): the captured graph is imported
  into mojolearn and its weights copied to the GPU once, and PyTorch only holds the input and output tensors. A model
  with an operation the import does not support is refused with every unsupported node named; nothing falls back to
  PyTorch, and symbolic (dynamic) shapes are refused. `mojolearn.import_model(model, example_inputs=...)` is the same
  import without `torch.compile`. `torch.ops.mojolearn.train` and the MAX `mojolearn_train` and
  `mojolearn_train_resume` operations fit a whole mojolearn `Sequential` model in one call. Install the framework
  with the `torch` or `max` extra (`pip install "mojolearn[torch]"`; on Linux `pip install mojolearn
  "mojolearn-core[torch]"`). `import mojolearn` never imports PyTorch or MAX.
- **Verification.** `python -m mojolearn verify` gains lanes for every new or changed public method, and each one is
  paired with a fault injection that the check is shown to catch. A release check also runs the estimators,
  preprocessing, the tokenizer, `Sequential` and the optimizers as standalone native programs with no Python present.
- **Measurements.** The measurement board covers every public API that computes, including all `mojolearn.metrics`
  functions, and compares each one with its opponent at the same explicit parameters; a pair whose parameters do not
  match is listed without a ratio.
- **Pooled fits.** Forest and other pooled fits no longer admit Python-list labels one element at a time, and pool
  workers share the available CPU quota instead of oversubscribing it.
- **Imports.** `import mojolearn` works on Python 3.13 and no longer loads NumPy. Results come back as native arrays;
  when NumPy is imported, the same calls return NumPy arrays with the same bits.
- **Fixes.** `metrics.max_error`, `SpectralEmbedding` with a precomputed graph, `QuadraticDiscriminantAnalysis`,
  ordered-target RMSE boosting and tokenizer vocabulary export no longer read freed memory. Gaussian process fit and
  predict read the kernel size natively. IVF-flat search pads a query whose probed lists hold fewer than `k` vectors with
  distance `inf` and id `-1` instead of raising. `parallel_classical.apply_kernel_method` returns float64, like the
  estimator's own `predict` and `transform`. Long sessions hold steady memory.
- **Clearer refusals.** `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis` store a `covariance_estimator`
  object and refuse it at `fit` by name; use the built-in `solver` and `shrinkage` options. Gradient boosting on CUDA
  refuses `max_depth` outside 0 to 16 before training starts, and `LinearRegression` and `Ridge` name the accepted types
  when they refuse a `sample_weight`.
- **Contributors.** A new incremental development build (`tools/development_build.py`) rebuilds only the binding groups
  whose sources changed and reuses content-addressed artifacts for the rest. Linux wheels build their AMD kernels with
  eight compiler workers by default (`MOJOLEARN_AMD_COMPILE_JOBS=1` keeps one), and wheel packaging refuses a wheel that
  mixes merged and per-binding layouts.

## 0.8.55 (published 2026-10-20)

- Import pretrained models: `mojolearn.import_model` takes a `torch.export.ExportedProgram` or an ONNX file (opset 13 or later) and returns a
  program that runs on the GPU in one call. Operations it cannot run are named in one error. In `identical` mode, mojolearn returns the same
  bits on Apple, NVIDIA and AMD GPUs, and an imported model inherits it.
- A verified model catalog, `mojolearn.models.catalog()`, lists pretrained models checked on Apple, NVIDIA and AMD GPUs, with the exact source,
  the import command and the output digest; `mojolearn.models.verify_catalog_entry(name)` repeats the check on your install. It covers
  ResNet-18, SqueezeNet 1.1, MobileNet-v3 small, ResNet-50, an MNIST network and SmolLM2-135M.
- `python -m mojolearn verify-model` checks a saved model on another GPU against the report saved beside it.
- Captured programs: `Session.capture` and `Session.run` record a model once and run it in one call; `Program.save` and
  `Session.load_program` store and reload it on any install.
- Load weights from PyTorch state dicts and safetensors files: `Sequential.load_state_dict` and `Session.load_weights`.
- Train custom models with `ops.Session`: optimizer steps on the GPU (`optimizer`, `step`, schedules), second derivatives (`vjp`, `jvp`,
  `hvp`, `backward(create_graph=True)`), and tensors of any rank (reshape, permute, broadcasting, axis reductions, batched matrix products,
  concatenation, convolution with groups, pooling).
- Save, load and resume `Sequential` training and session state exactly; `Sequential.export` saves a model for inference.
- `Sequential` accepts inputs of any numeric dtype and memory layout without copying them first.

## 0.8.54 (published 2026-10-20)

- A native autograd engine: every operation records its gradient, and the backward pass runs on the GPU. In
  `identical` mode, mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs, and models you build on the
  engine inherit it.
- `mojolearn.Sequential`: build a feed-forward model layer by layer (linear, activations, layer norm, residual
  connections), choose its loss, optimizer and learning-rate schedule with `compile`, then `fit`, `predict` and
  `predict_proba`.
- `mojolearn.ops.Session`: compose your own inference or training algorithm from mojolearn's operations, with
  gradients through `Session(record=True)`, `backward` and `grad`.
- The engine's optimizers (SGD with momentum and Nesterov, Adam, AdamW), losses (squared, absolute, Huber, binary
  and multiclass cross-entropy), metrics (accuracy, log loss, ROC AUC) and data steps (seeded shuffling, batching
  and dropout) give the same results on every vendor.
- The MLP, recurrent, transformer, Mamba, Samba, convolutional and language-model trainers train through the engine;
  it is their only backward pass. Their results are unchanged.
- MLP training is faster on NVIDIA and AMD GPUs through a split-K matrix product and a fused loss block.
- The VAR Cholesky solve returns the partial factor when a pivot is not positive, and the layer-norm statistics seam
  check matches the kernel again.
- New guide: Build your own model.

## 0.8.53 (published 2026-10-19)

- Linux installs include NVIDIA PTX through the automatically installed, exact-version
  `mojolearn-nvidia-ptx` dependency. Native NVIDIA and PTX payloads each fit within PyPI's per-file limit.
  The installation command remains `pip install mojolearn`.

## 0.8.52 (published 2026-10-18)

- `SGDClassifier`, `SGDRegressor`, `Perceptron` and the passive-aggressive estimators fit small and unscaled datasets as
  well as scikit-learn with the default `batch_size='auto'`: each epoch takes more update steps, and `SGDClassifier` sums
  its rows' updates on scikit-learn's learning-rate schedule.
- Arrays of `dtype=object` holding numbers are accepted the way scikit-learn accepts them.
- Gradient boosting: multiclass, one-vs-all and multi-target (`MultiRMSE`) leaf values are computed entirely on the GPU, and
  categorical-feature predictions expand their features on the GPU. Fewer waits between boosting rounds.
- Factor analysis in `fast` mode on Apple GPUs waits less often during its decomposition and is now faster than
  `identical` mode once its GPU programs are compiled.
- IVF-Flat searches with `k > 32` return the same distances as the other search paths in `identical` mode.
- `parallel_ensemble.score_isolation_forest` and `parallel_classical.predict_svm` return exactly what the single-device
  estimators return.

## 0.8.51 (published 2026-10-17)

- `SGDClassifier` and `Perceptron` default to `batch_size='auto'` again: the fixed default of 0.8.50 (`4096` and `256`)
  took one full-batch step per epoch on datasets smaller than the batch and underfit unscaled small datasets.

## 0.8.50 (published 2026-10-17)

- `SGDClassifier` and `Perceptron` default to a fixed minibatch again (`batch_size=4096` and `batch_size=256`): on these two,
  the row-count choice was slower and less accurate on small datasets. `batch_size='auto'` is still accepted.
  `SGDRegressor` and `PassiveAggressiveClassifier` keep `batch_size='auto'` as their default.
- Gradient boosting, factor analysis, Huber regression and spectral embedding: per-leaf and per-coefficient reductions
  and copies that ran on the CPU now run on the device. Results are unchanged in `identical` mode.

## 0.8.49 (published 2026-10-16)

- On AMD GPUs, each process now starts in under a second, and several processes can share one GPU. MAX's device memory
  manager is bounded to 1 GiB per process (`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE`; your own setting takes precedence).
- `python -m mojolearn verify` runs about 3 to 20 times faster: cells run in batches inside one worker process, and a
  crashed batch's remaining cells rerun one per process. `--fresh-process-per-cell` keeps the previous behavior.
- The bundled reference covers this release: `verify` reports every lane, including the ones whose results changed in
  0.8.47 and 0.8.48. In `identical` mode, mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## 0.8.48 (published 2026-10-16)

- scikit-learn's own estimator checks (`sklearn.utils.estimator_checks`) pass for every public estimator, except the checks
  scikit-learn itself excuses for its estimator of the same name, and float32 results compared at float64 tolerance.
- Input is checked the way scikit-learn checks it, with scikit-learn's messages: sparse, complex, empty and 1-D input, NaN or
  infinity in `X` or `y`, a missing `y`, a column-vector `y`, a continuous target passed to a classifier, and a feature count that
  differs from the one seen in `fit`. `n_features_in_` and `feature_names_in_` are set by `fit`. pandas DataFrames and Series are
  accepted wherever arrays are.
- Results are NumPy arrays: `predict`, `predict_proba`, `decision_function`, `transform` and the fitted attributes (`coef_`,
  `labels_`, ...) return `numpy.ndarray`. Methods that only exist for some settings (for example `predict` on `DBSCAN` without
  stored prediction data, or `predict_proba` on `SVC` without `probability=True`) are absent, as in scikit-learn.
- `sample_weight` works, and fitting with weights is equivalent to repeating or removing rows, on `LogisticRegression`,
  `LinearSVC`, `LinearSVR`, `ElasticNet`, `Lasso`, `LassoCV`, `ElasticNetCV`, `Ridge`, `RandomForestClassifier`,
  `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor`, the decision trees, `SVC`, `SVR`, `Bagging`, `Voting`
  and `Stacking`. `class_weight` works on `LogisticRegression`, `LinearSVC` and the tree ensembles.
- Class labels can be strings on every classifier, including `KNeighborsClassifier`.
- New defaults match scikit-learn: `SVC(decision_function_shape='ovr')` and `AgglomerativeClustering(connectivity=None)`.
  `SGDClassifier`, `SGDRegressor`, `Perceptron` and `PassiveAggressiveClassifier` choose their minibatch size from the number of
  rows (`batch_size='auto'`), so small datasets fit as well as large ones.
- Fixes: `DecisionTreeClassifier` and `DecisionTreeRegressor` fit again; `Ridge`, `PCA` and `TSNE` accept one feature or one
  component; `ElasticNet` and `Lasso` predict a single row; `SpectralClustering`, `IncrementalPCA` and `GaussianProcessRegressor`
  fit small or poorly conditioned data that scikit-learn fits; `LabelPropagation` and `LabelSpreading` work under
  `cross_val_score`; `MultiOutputClassifier` has `score`; the CV estimators accept scikit-learn's CV splitters.
- In `identical` mode, mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. Results change in this release for
  `QuantileRegressor`, and for weighted fits of the trees and `GaussianProcessRegressor`, on every GPU and the CPU together.

## 0.8.46 (published 2026-10-15)

- Every public estimator works with scikit-learn's tools: `get_params`, `set_params`, `clone`, tags,
  `Pipeline`, `GridSearchCV` and `cross_val_score`. Classifiers and regressors without a `score` method now have
  one (accuracy and R²). `MLPClassifier`, `MLPRegressor`, the LSTM and GRU models and the forecasting models
  (`AutoARIMA`, `ETS`, the Theta and Croston models, `GARCH`) are included.
- scikit-learn's import paths work: for example `from mojolearn.linear_model import Lasso`, and the new modules
  `mojolearn.naive_bayes`, `discriminant_analysis`, `cross_decomposition`, `isotonic`, `semi_supervised`,
  `kernel_approximation`, `kernel_ridge`, `gaussian_process`, `covariance`, `impute`, `feature_selection`,
  `random_projection`, `tree`, `calibration`, `multiclass`, `multioutput` and `neural_network`.
- The naive Bayes classifiers, `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`, `LabelPropagation`,
  `LabelSpreading` and `NearestCentroid` are classifiers to scikit-learn, so `cross_val_score` splits their folds
  by class, as scikit-learn does.
- `ARDRegression` retries a failed float32 factorization with a stabilized one instead of continuing with it.
  `KNNImputer` averages all donors tied at the k-th distance. `CagraIndex` searches with a minimum seed and
  iteration budget. These change results in `identical` mode on every GPU and the CPU together.
- In `fast` mode on Apple GPUs, `mojolearn.linalg.matmul_bf16` runs, and float32 matrix products whose inner
  dimension is not a multiple of the kernel's block run up to 20 times faster.

## 0.8.45 (published 2026-10-14)

- `TSNE` takes `post_exaggeration_learning_rate_factor` (default 1.0): the step size after the early exaggeration
  phase is `learning_rate` times this factor. 2.0 runs cuML's schedule. Results at the default are unchanged.
- `IVFSQIndex` takes `max_train_points_per_cluster` (default None), cuVS's `ivf_sq` setting of the same name: the
  coarse k-means and the quantization ranges train on `min(n_samples, m * n_lists)` evenly spaced rows. Results at
  the default are unchanged.
- `python -m mojolearn identity` runs again. It compares this machine against the identity record taken from the
  0.8.44 wheels on Apple M4, NVIDIA L40S and AMD MI325X GPUs (454 lanes, 4086 cells, the same bits on all three).

## 0.8.44 (published 2026-10-13)

- Gradient boosting with `grow_policy="Lossguide"` (and any fit where `max_leaves` is below `2**max_depth`) no longer
  writes past a host buffer when it reads leaf statistics back from the GPU. On Apple this could crash the process
  intermittently.
- Two-level feature-frequency boosting computes the correct leaf values on NVIDIA, AMD and the CPU: the leaf step read
  per-row statistics at the wrong position after the rows were reordered. Apple was already correct; all four now agree.
- `eigh` on the CPU uses the same tridiagonal solver as the GPU from 64 columns up, so KernelPCA, FastICA, factor
  rotations, FactorAnalysis and MinCovDet give the same bits on the CPU and the GPU. The tridiagonal solver flushes
  subnormal values the same way on every device.
- `python -m mojolearn verify --all` records a check whose worker crashes and continues with the rest, instead of
  stopping the whole run. The run still reports the crash and exits non-zero.
- Verification covers `eigh` and its consumers at 72 and 128 columns.
- The `deterministic` numeric mode has been removed; use `identical`.
- `mojolearn doctor` recognizes the published Linux wheels: it lists the installed `mojolearn-nvidia` and
  `mojolearn-amd` packages and their GPU architecture sets, and reports whether the backend loaded instead of
  saying no Linux wheel is published.
- Correct the IDENTICAL verifier: Apple, NVIDIA and AMD must use the same reference hashes.
  Remove the Apple-only lookup introduced in 0.8.43 and restore Apple participation in reference
  conflicts and corroboration. Apple FAST has no identity promise; it does not exempt IDENTICAL.
  This corrects verification and the documented contract.

## 0.8.43 (published 2026-10-13)

- MinCovDet and EllipticEnvelope fit data with many features: the chi-squared distribution function no longer
  underflows in its upper tail (series below a + 1, continued fraction above it), so the consistency factor is finite at
  220 features, and the factor itself is computed in compiled code. The IDENTICAL C-step uses a Cholesky factor per
  candidate for the determinant and the solve (NVIDIA L40S: 186 s -> 169 s on the 100,000 x 220 board fit, same
  quality). FAST on Apple processes the candidates in groups that fit device memory, so 100,000-row fits complete.
- GaussianMixture FAST on Apple accumulates covariances and their Cholesky factors in compensated float-float
  arithmetic (up to 32 features), so fits that FAST refused as ill-defined now complete.
- Identity re-records select far fewer lanes: rows admitted by the last release are measured from that release, files
  that only route the CPU bindings no longer select the GPU columns, and a NumPy call no longer reads as a harness-wide
  change (`tools/identity_columns.py changed-lanes`, `tools/lane_select.py`).

- Release (lane release-no-rented-smoke): releases rent nothing. `tools/release.py --smoke-via lq` (the default) runs
  the NVIDIA and AMD wheel columns on the nv and amd boxes we already hold: `tools/release_lq_smoke.py` copies the final
  wheels there, queues `tools/release_wheel_smoke.sh --local` with `lq add --front` (next after the running job, ahead of
  the grid queue, no binding build) and brings the receipts home. The Hopper column runs only with `--hopper-box`;
  without one publish-nvidia no longer waits for it, the sm_90a payload publishes on its GitHub build receipt and the
  alpha manifest and vendor README say its smoke was not run. `--smoke-via rent` keeps the old rented smoke.

- Board (lane shap-xvendor-identity): the kernel-shap and permutation-shap cells were the board's only two cross-vendor
  digest disagreements. The explainer kernels are integer soft-float64 units, the same words on NVIDIA and AMD; the model
  the harness handed them (a NumPy/LAPACK ridge: dgemm, dgesv, dgemv on each box's host CPU) and the `exact` reference
  the digest hashes were the box's bits. Our arm now explains this library's device ridge (`mojolearn.RidgeCV(alphas=[1.0])`,
  the ridge-cv lane's x_linear fit and predict, identical across the vendors on every grid run), fit before the clock, and the
  exact reference folds the background mean in one fixed order. The opponents keep the NumPy ridge they were scored with
  (no re-score); `tools/shap_xvendor_probe.py` prints both models' digests per box.

## 0.8.42 (published 2026-10-12)

- LARS and LassoLars on Apple use the same blocked Gram fold as NVIDIA and AMD: every LARS cell now matches the
  NVIDIA, AMD and host digests bit for bit (the Apple exclusion in `x_linear/device.mojo` is gone).
- KernelPCA: the device eigensolver (tridiagonal from n = 64) is the same on every vendor; NVIDIA, AMD and Apple agree
  bit for bit, and the host column keeps its Jacobi solver. Notes at the dispatch sites in `_expansion_neighbors.py`.
- resnet-block and conv2d board cells are scored against a rebuilt host reference (0.0 relative error on AMD).
- Docstrings of the public API rewritten for users (docs.mojolearn.org): what each estimator does, parameters, returns,
  examples. Project URLs in the package metadata point at mojolearn.org and docs.mojolearn.org.
- Identity reference table regenerated from an NVIDIA RTX 4090 (sm_89) column and an AMD MI325X (gfx942) column at the
  same code; the admit accepts vendor columns recorded at commits that differ only in docs or docstrings.
- Release tooling: the changed-lane selector no longer re-records every lane for A/B records or packed runtime
  libraries; the release tool finds the system CA bundle when the interpreter has none. The NVIDIA wheel stays sm_89
  only (PTX slot registered, unshipped).

## 0.8.41 (published 2026-10-12)

- Linux core, mojolearn-nvidia and mojolearn-amd (0.8.39 and 0.8.40 published macOS only: the packer still demanded the
  PTX slot in the NVIDIA wheel). The NVIDIA wheel is sm_89 only, as in 0.8.38; the PTX slot (sm_80) stays registered,
  built and recorded but unshipped while the 134 MiB wheel is over PyPI's 100 MiB limit.

## 0.8.40 (published 2026-10-12, macOS only)

- Linux core, mojolearn-nvidia and mojolearn-amd from the 0.8.39 source plus one loader fix. 0.8.39 published macOS
  only: its NVIDIA wheel packed at 134 MiB with the PTX slot beside sm_89, over PyPI's 100 MiB limit, and the 0.8.39
  loader refused an NVIDIA wheel without that slot.
- NVIDIA wheel: sm_89 only, as in 0.8.38. The PTX slot (sm_80, for Hopper and Blackwell) is built and recorded but
  not shipped (`gpu_plugins.ptx_shipped=False`); the loader accepts the wheel without it. It ships when PyPI raises
  the mojolearn-nvidia file limit.

## 0.8.39 (published 2026-10-12, macOS only)

- Wave-2 IDENTICAL defaults, each decided by a same-box A/B on NVIDIA L40S and AMD MI325X (one run per arm, average of
  the two vendors, digests equal across vendors). New defaults, each with a `_OFF` define that restores the old path:
  CNN resident grads (no host waits inside conv/BN/pool calls; global pools 0.08x), BatchNorm grid statistics (0.47x,
  bits change, host column agrees), speculative Nelder-Mead for theta and no-season ETS (0.10-0.34x), the ETS(A, A|Ad, N)
  team (0.015x, forecast error unchanged), register-tiled float Gram for ridge (0.95x), range-pass radix sort for the
  prep lanes (0.95x), KDE query tiles (0.34x on taxi, 1.24x on istella), lean KNNImputer fit (0.09x), one-block SVC
  solve (0.69x), resident permutation SHAP (0.02-0.10x), resident MiniBatchKMeans (0.43x), strided IVF-PQ trainset
  (0.46x, recall up). Also from the owed round: ElasticNetCV score blocks 1024 (0.94x).
- Nineteen wave-2 experiments that lost or stayed within noise were deleted with tombstones, restore patches under
  experiments/removed/ and guard refusals (docs/TOMBSTONES.md); three owed losers likewise (LM grouped Adam, Mamba-3 S17
  tail double buffer, Mamba-1 affine-prefix scan).
- Reference table re-recorded for the lanes whose bits changed (NVIDIA == AMD), every other row kept.
- Board tools: the neural layer lanes' quality cells read the fixtures again (the host-quality child now receives the
  fixture directory and the dataset).

## 0.8.38 (published 2026-10-10)

- Linux only (macOS stays at 0.8.37): the Linux core, mojolearn-nvidia and mojolearn-amd, from the 0.8.37 source plus
  the release fixes below. 0.8.37 published macOS and mojolearn-amd only; its Linux core and NVIDIA plugin never shipped.
- 0.8.38 NVIDIA wheel: sm_89 only; H100 (sm_90) is not supported in this release: the sm_89 cubins carry no PTX, the
  loader never crosses a compute-capability major, and the wheel bundles no PTX fallback, so the import refuses with no
  compatible native set. sm_90a returns when PyPI raises the mojolearn-nvidia file-size limit (with it the wheel is
  134.6 MiB, over the 100 MiB default).
- verify-causal-lm --compare: host vs device, the KV/state digest is recorded, not required (logits and every other part
  must match; device vs device stays exact). Identity is required NVIDIA vs AMD only (2026-10-07).

## 0.8.37 (published 2026-10-10)

- IDENTICAL defaults flipped from the switch grid run ge123e6f9 (NVIDIA L40S and AMD MI325X, full board data, one run per arm;
  verdict = the average of the two vendors against the measured noise floor): Ridge and OLS solve the Gram system (Ridge taxi
  50.0 -> 4.8 ms NVIDIA, 16.3 -> 3.0 ms AMD; OLS taxi 34.0 -> 17.5 / 14.5 -> 8.1 ms), TSQR leaves of 2048 rows for OLS and
  randomized SVD, ordered GBDT T22 with the grid-fold standard (istella 54.4 -> 36.7 s NVIDIA), histogram replication by device
  SM count for every GBDT lane, loss-guide batch 128, the KMeans centroid fold for KMeans, GMM and IVF initialization, and the IVF
  direct distance. Each old path stays selectable with a `_OFF` define for the grid; the switch declarations cite the numbers.
  Bits change for the Gram solve, the ordered grid-fold, the 2048-row TSQR leaves and the IVF direct distance (host column follows).
- Five grid losers deleted with tombstone comments at every site, verdict and ratio in the guard refusals, and rows in
  `docs/apple-fast/EXPERIMENTS.md`: C25 projection reuse, C58 shared prep, the QN IDN deconvolution, the GMM symmetric covariance
  (1.84x / 1.45x slower, -0.78% log-likelihood) and T19 (quality loss).
- Board: two clocks per cell (whole operation including the host-to-device copy, and kernel only) with the copy's source; ratios
  against torch GPU arms use kernel/kernel, every other opponent whole/whole; `tools/board_clock_audit.py` reports which clock
  each stored cell is. Our arm records its copy separately in both the classical and the algos drivers; no opponent is re-scored.
- Tooling: the per-algorithm switch grid (`tools/six_lane_grid.py`, full factorial up to 128 configurations else pairwise),
  the decision roll-up (`tools/six_lane_grid_decide.py`), the lq route with prebuilt binding stores, and the second-pass renderer.

## 0.8.36 (published 2026-10-03)

`python -m mojolearn verify` works again: the bundled reference table and the 58 portable models are regenerated from columns recorded on NVIDIA (L40S, sm_89), AMD (MI325X, gfx942), Apple (M4, Metal) and the host column at this release's code (0.8.35 shipped a stale table, so `verify --quick` stopped at its self-test). `verify --quick` reads VERIFIED on 32 of 32 lanes. Releases now refuse to publish when `verify --self-test` fails on the built wheel.

### Fixed
- `import mojolearn` on every platform after a merge regression; CPU-only installs: RF, ExtraTrees, decision trees, ensembles, SHAP, IsolationForest, Ridge and DART no longer call GPU-only entries; LinearRegression fits on CPU-only installs; host Lasso/ElasticNet argument count; host GBDT accepts one-border features and binary class_weights; non-metric MDS no longer overruns isotonic buffers (segfault).
- Depthwise GBDT on subnormal inputs (Metal flushed subnormals in the binarize compare); FastICA on duplicate columns; FactorAnalysis overflow on wide data; SVC sample weights; int15 quantization on Apple (shared page over 32 KiB); feature-frequency GBDT use-after-free on NVIDIA; TreeSHAP on Metal; gp-optimize seed; IDENTICAL BayesianRidge on data with null directions (istella r2 restored).

### Changed (GPU path only, in parallel; Python is glue)
- Device L-BFGS for Huber, LogisticRegressionCV and the GP hyperparameters; BGMM, OPTICS xi, SGD epoch end and shuffle, Cholesky logdet and rank-one update, QR, QN sums, Boruvka, IVF query/extend, MoE grouping and resample statistics on the device.
- Runtime compute moved from Python into Mojo: CV folds and splitters, schedules, weight init (counter-based), scores, label maps, prep, tokenizer/BPE, token prefetch and multi-GPU dispatch (no Python worker threads).
- Apple FAST defaults merged by the Apple FAST lanes since 0.8.35.

### Bits that change from 0.8.35 (same on every vendor and the host column)
Huber, LogisticRegressionCV and GP optimizer state; BGMM (float-float); OPTICS xi ratio tests; SGD epoch order (keyed Feistel permutation); Cholesky logdet for n > 256; GLM multiclass bias; resample standard error and BCa; t-SNE normalizer and KL total; RNN/CNN/MLP/t-SNE weight init and shuffles; BayesianRidge on near-null directions; non-metric MDS.

### Known
Eight verifier lanes still disagree across vendors on a few cells (umap and par-graph-umap ties batch, OPTICS metrics and nearest centroid on denormal, three x_prep lanes); those cells carry no reference until the fix in 0.8.37.

## 0.8.35 (published 2026-10-03)

GPU fits, transforms and predictions no longer contain CPU steps: the host-route debt went from 816 rows to 32: 18 are the CPU-only column's host-pool row passes (PR #86) and 14 are small scalar or k-sized steps. Main at b2f5fa7f2 builds every binding on NVIDIA (sm_89), AMD (gfx942) and Apple Metal. IDENTICAL means the same bits across hardware within a release; bits change from 0.8.34 where a fold order changed (listed below).

### Changed (GPU path only, in parallel)
- Linear: the one-block `fit_kernel` is deleted. QuantileRegressor, ARD, Ridge/RidgeCV/RidgeClassifier, LARS and weighted BayesianRidge read rows on the grid; PAVA (IsotonicRegression) is parallel; LogisticRegressionCV fold ids and held-out scores are built on the device; RidgeCV k-fold scoring is blocked.
- Decomposition: eigh and the kit SVD use round-robin Jacobi at every size (one-block fallbacks deleted); LTSA, Hessian and modified LLE solve their local eigenproblems in batches; `sparse_encode` lars runs per row on the device; the Lanczos projected eigensolve and `eigh` UPLO run on the device.
- SVGP, GPR fit/predict and LabelPropagation/LabelSpreading stay resident on the device; SVC probability folds and working-set selection run on the grid; the GPU GaussianProcessClassifier no longer loads host code.
- Clustering: AgglomerativeClustering with `connectivity`, OPTICS ordering, MeanShift and AffinityPropagation post-processing, k-means++ seeding and BGMM responsibilities run on the device.
- HDBSCAN: condensed tree, stability, EOM/leaf selection, labels, prediction data, the sparse mutual-reachability MST (device Boruvka) and core-distance kNN run on the device.
- Metrics: ROC/PR curves, roc_auc_score and average_precision_score run fully on the device; KernelExplainer and PermutationExplainer build coalitions in device batches.
- The GPU GBDT class no longer imports host code; `language_model` and `neural_inference` load on first use.
- AMD attention forward uses MFMA by default (PR #63); the x_linear host column uses the host pool for row passes (PR #86); SGD host predictor tracks subnormal partials (PR #85).
- Apple FAST defaults merged by the Apple FAST lanes since 0.8.34.

### Bits that change from 0.8.34 (same on every vendor and the host column)
eigh and x_decomp SVD (round-robin order, float32 convergence test); LTSA/Hessian/modified LLE; Lanczos column signs; k-means sum scale and k-means++ picks; MinCovDet; OneClassSVM rho; GBDT boost_from_average bias; SVC probA_/probB_ and the probability-CV shuffle; t-SNE Z sum; QuantileRegressor; IsotonicRegression pooling; weighted BayesianRidge, weighted Ridge and RidgeCV scores; ARD starting variance; GPR y^T alpha and lml for n > 2048; HDBSCAN stabilities; BGMM lower bound; weighted ROC/PR curves; AUC/AP (float-float fold instead of fsum, about 1e-14 relative); KernelExplainer sampled coalitions (paired draws).

## 0.8.34 (published 2026-10-01)

Every change below was measured on the NVIDIA L40S, the AMD MI325X and the Apple M3 Ultra before merging, with the same digests on every vendor and the same bits as the route it replaces unless it says otherwise.

### Changed (neural)
- Attention stack (PR #65, with #58-#61): lm-train-step 41.3 -> 37.0 ms on NVIDIA and 75.5 -> 58.5 ms on AMD.
- Pooled logits host storage (PR #67): lm-forward 51.4 -> 17.1 ms on NVIDIA and 37.6 -> 22.7 ms on AMD.
- Download pipeline (PR #57): lm-forward -10% on NVIDIA, -6% on AMD.
- Grouped GEMM reuses the caller's workspace on NVIDIA (PR #68) and the NVIDIA short-k tile rule (PR #69): L40S train step -6% together.
- dK/dV block of 16 rows as the AMD default (PR #71): dK/dV 0.60 -> 0.44 ms per layer, MI325X train step -2%.
- AMD GEMM tile minimum of 1024 blocks (PR #55): AMD lm-train-step 101 -> 75 ms; AMD split-plan cap of 1M cells (PR #52): 1.2x.
- regs2h as the AMD S16 default (PR #50): samba-train-step -10% on AMD.
- Apple: byte-LM transport defaults (PR #51, lm-forward 1.3x), byte-LM device arenas (PR #53, lm-train-step 1.48x), matrix-unit attention forward stagings (PR #54, lm-forward 77.7 -> 66.8 ms) and dK/dV transposed staging off (PR #70, train step -12%).

### Changed (classical)
- GLM fits stop on the Newton decrement and run on the host route (PR #73); on NVIDIA, gamma and tweedie keep the device route. Poisson on the taxi block: 49.1 s -> 2.1 s on NVIDIA, 78.4 s -> 1.4 s on AMD. The fitted coefficients change and are the same on every vendor.
- SVD U from the sliced orthogonalization (PR #23): new U bits, the same on all three vendors; svd taxi 2-4.7x.

## 0.8.33 (published 2026-10-01)

Every change below was measured before merging, with the same digests on NVIDIA, AMD and Apple (or on every vendor named) and the same bits as the route it replaces unless it says otherwise.

### Fixed
- Mamba-3 and Samba training on Apple GPUs (PR #28). In 0.8.32 a threadgroup page larger than the Metal limit made Mamba-3 backward fail on Apple. It runs again on the M3 Ultra, and its digests equal NVIDIA and AMD.
- Fix Lars (DEVIATION 5010): an active coefficient that crosses zero no longer flips its sign in the equiangular step. That flip came from scikit-learn's lar method, and it makes the path diverge. On the bench board's Istella regression cell, held-out R2 goes from -1.36 to 0.309 (least squares 0.330). scikit-learn's own Lars scores -4e13 on that cell. Lars fits without a crossing, and every LassoLars fit, keep the same bits.
- The k-means++ float scan now runs at a 32-lane warp on every vendor, so IVF and k-means seeding give the same bits on NVIDIA, AMD, the CPU and Metal. The identity harness inputs no longer depend on the host BLAS.
- The IVF filter (PR #48): check-ivf passes in both tiers on all three vendors.

### Changed (classical)
- Louvain as a sparse walk, 61-66x on AMD and NVIDIA (PR #20).
- GARCH series as host tasks, 93-128x on the AMD box (PR #21).
- Prophet series as host tasks, 30-186x on both GPUs (PR #30).
- Connected components as a sparse walk, 8-20x on both GPUs (PR #27).
- PageRank over the nonzero cells, 5-53x on all three vendors (PR #35).
- TreeSHAP rows over host tasks, 12-31x on all three vendors (PR #36).
- Gaussian and sparse random projection, 2.1-5.1x on AMD, NVIDIA and Apple (PR #32).
- Blocked LU (PR #37) and the LU solve host walk (PR #42): LU cells 3.7-13x on all three vendors.
- Bit-inert geqrf/orgqr kernels, QR and SVD 1.3-4.6x on both GPUs (PR #24); the QR host walk is the default on AMD and Apple, 2.2-4.9x, with the device route kept on NVIDIA (PR #41).
- TSQR steps split into reflector and apply kernels: SVD 1.8-2.7x, full PCA 5-8x (PR #43).
- IVF search grouped by list, 3-8x on AMD and NVIDIA (PR #47); the IVF build uploads the caller's list directly (PR #39).

### Changed (neural)
- Mamba-3 backward 2.5x on Metal with the Apple half-page S16 arms (PR #44).
- Mixture-of-experts tiled expert products, 6.0-7.5x on NVIDIA and AMD (PR #34).
- Embedding transfers, 1.8-7.9x (PR #33).
- The pooled resident optimizer with the staged Apple download: Apple optimizer cells 3.6-3.9x (PR #31). The pool is the Apple default only; NVIDIA and AMD keep the earlier transport, same bytes (PR #38).
- Apple layernorm 2.1x through pooled stages and device buffers in the sequence executor (PR #45).
- Byte LM inference with masked keys skipped and key packs, lm-infer 1.28x (PR #16, #17, #22).
- Host training and inference passes over host tasks (PR #14, #15, #18, #25, #26, #29), each gated bit for bit on Zen 4 and Zen 5 hosts.

### Documentation
- The identity contract now reads: IDENTICAL means the same bits across hardware within a release; bits may change between alpha releases.

Reuse completed checks on merged main. No fresh numerical verification or installed wheel smoke is run for this release.

## 0.8.32 (published 2026-10-01)

- Ship merged main: KernelPCA GPU top-k Lanczos on by default in scope (exact dense path otherwise), ordered-boosting speed with the Apple 256-thread histogram cap, the GBDT split-score fix (gradients snapped onto the histogram's fixed-point grid), the fused small-MLP training step, and the strides, S16 and priority passes on the neural kernels.
- Ship neural pass 4 (PR #8): optimizer moments stay resident on the device between steps for AdamW, Adam and SGD (every byte equal to the per-step route on NVIDIA and AMD). The Mamba-3 S16 arm defaults to regs2 on AMD and regs elsewhere, same bits.
- Ship the byte LM CPU inference token split (PR #10) and the CPU training step over host tasks (PR #11, #12), same bits as before.
- AMD MI325X checks of the 2026-09-30 merges are in bench/results/amd-verify-20260930. They found three differences that the released 0.8.31 wheel has too: SGD with regularization and LARS at 200k rows follow the host CPU model (not the GPU vendor), and IVF at 40k rows differs on the AMD GPU. These are not fixed in this release.
- Reuse completed checks on merged main. No fresh numerical verification or installed wheel smoke is run for this release.

## 0.8.31 (published 2026-09-29)

- Ship the merged HDBSCAN sparse mutual-reachability MST, preserving exact tie order and avoiding the quadratic graph above 46,340 rows. The lane passed Apple, NVIDIA and AMD identity checks, including matching 70,000-row card hashes.
- Ship the merged Nystroem stable radix basis sort, replacing quadratic ranking and removing the 4,096-row pool bound. The lane passed Apple, NVIDIA and AMD checks, including 100,000 rows.
- Reuse completed checks on merged main and unchanged native binaries. No fresh numerical verification or installed wheel smoke is run for this release.

## 0.8.30 (published 2026-09-29)

- Ship the merged LLE iterative route above 200 rows and bounded dense QR/Jacobi SVD launches with poisoned read-back on Metal.
- Reuse the completed AMD MI325X, NVIDIA A40 and M2 Pro checks across 18 decomposition lanes. No fresh numerical verification or installed wheel smoke is run for this release.

## 0.8.29 (published 2026-09-29)

- Ship the merged Bayesian Gaussian mixture covariance fix: deterministic GEMM accumulation replaces the long float32 sum. The lane passed Apple, NVIDIA and AMD identity checks before merging.
- Ship the merged DBSCAN edge-count fix: keep exact 64-bit totals and halve batches when their CSR would exceed int32 capacity. The lane passed Apple, NVIDIA and AMD identity checks, including the five-billion-edge case.
- Build from current main, retaining the shipped verifier/compare improvements and LabelBinarizer inverse-transform correction. Reuse completed lane qualification; do not repeat numerical certification for merged fixes.


### Added
- `mojolearn.linalg.matmul_int15`, with `quantize_int15` and `dequantize_int15`: a 15-bit integer matrix product under the contract `mojolearn.identical.gemm.int15i64.v1`. Each row of each operand is quantized from its float32 values to 15-bit integer codes with one power-of-two scale, split into two int8 planes, and multiplied on the integer matrix units with exact integer sums, so the result is the same bits on NVIDIA, AMD, Apple and the CPU. A contracted extent above `linalg.INT15_MAX_K` (65536) is refused by name. The same bits were recorded on an H100, an MI325X, an M3 Ultra and an M2 Pro over 178 cases, and every sabotage arm of its gates was seen failing. The technique is an application of known work (the Ozaki scheme on integer matrix units, and fixed-point arithmetic); nothing here is new.
- The tuned integer matrix unit kernels behind it, a parallel quantizer, their gates (`pixi run check-gemm-int15`, `check-gemm-lowbit`, `check-gemm-int8-mma-tuned`, `check-gemm-int8-pieces-tuned`, each with an arm that must fail), and the timing harnesses and their results under `bench/results/`.
- A selector for the number format of the matrix products: `mojolearn.numeric_profile()`, `mojolearn.set_numeric_profile()`, `mojolearn.numeric_profiles()`, `mojolearn.numeric_profile_measured()` and `numeric_profile=` on model loading and on `TransformerBlock`. Two profiles are registered: `fp32_v1` and `fixed15_v1`.

### Changed
- **FP32 remains the default; `fixed15_v1` is opt-in.** The unreleased default flip was reverted at the user's request. `mojolearn.models.CausalLM` and `ParallelCausalLM` use `fp32_v1` unless explicitly opted in through `numeric_profile="fixed15_v1"`, `set_numeric_profile("fixed15_v1")`, or `MOJOLEARN_NUMERIC_PROFILE=fixed15_v1`. Under that opt-in, transformer projections, the output head and Q.K^T use 15-bit integer products. P.V, norms, RoPE, softmax and residuals stay float32. The following results describe the optional profile, not default execution:
  - Different bits. The logits are not the ones earlier versions returned for the same model and input.
  - The same bits on every vendor. The new logits are identical on NVIDIA, AMD, Apple and the CPU, and decoding token by token gives the same logits as one prefill. SmolLM2-360M's full logits were recorded with the same hash on an RTX 4090, an H100, an MI325X, an M2 Pro and the CPU.
  - Quality. Held-out perplexity of SmolLM2-360M changed by +0.0006% on enwik8 and +0.0033% on pile_github against `fp32_v1`, both within +0.004%.
  - Time. A 512-token prefill of SmolLM2-360M takes 0.34 to 0.40 of `fp32_v1`'s time on an RTX 4090, 0.64 to 0.68 on an H100 and 0.85 to 0.89 on an MI325X. It is slower on Apple at large shapes: the 15-bit product at the model's 512-token rows takes 3.4 to 3.65 times the float32 product's time on an M3 Ultra and an M2 Pro. On Apple, the first model that uses the profile raises a `NumericProfileSpeedWarning` once.
  - Opt-in `generate` on NVIDIA runs one resident session under `fixed15_v1`, as it does under `fp32_v1`. The blocks' and the head's 15-bit weights stay on the device, products of up to 16 rows take the decode kernel, and the attention scores of every head are computed in one launch. Its tokens and logits are bit-identical to the per-layer route. From a 512-token SmolLM2-360M prompt, `generate` took this much of `fp32_v1`'s resident session's time: 0.92 (32 new tokens) and 0.95 (128) on an H100, and 0.91 and 0.88 on an RTX 4090. Per decode token it took 25.2 against 26.1 ms on the H100 and 19.1 against 22.3 ms on the 4090 (7 alternated rounds). Both profiles prescribe the same arithmetic across vendors; the default is FP32 everywhere. The opt-in has costs on AMD and Apple:
  - On AMD and Apple, the resident session under `fixed15_v1` has not been gated, so `generate` there runs the per-layer route, where under `fp32_v1` it ran the resident session. Against `fp32_v1`'s resident session, that `generate` has not been measured on AMD. On an MI325X the whole model on the per-layer route took 0.87 of `fp32_v1`'s per-layer time at prefill and 0.65 per decode token.
  - On Apple the opt-in profile is slower. SmolLM2-360M's whole model on an M2 Pro took 4.5 times `fp32_v1`'s time at prefill and 2.6 times per decode token (per-layer route, both profiles).
- **What does not change.** Mamba models, a `TransformerBlock` built directly, and every trainer (the optimizers, `SambaStack`, the byte language model trainers) still compute `fp32_v1` when you name nothing, and a model's `numeric_profile` attribute tells you which profile it runs. Training under `fixed15_v1` is refused by name. So is `fixed15_v1` on a Mamba model. A saved state with no profile field is read as `fp32_v1`. The `hf-causal-lm` and `par-causal-lm` verifier lanes load `fp32_v1` by name, because their reference digests were recorded under it.
- **Default arithmetic stays FP32 without configuration.** To override an explicit process/environment opt-in, pass `numeric_profile="fp32_v1"` to `CausalLM.load`. Existing states retain their recorded profile when restored. No fixed15 kernel arithmetic was removed or changed by restoring the default; the wheel still includes the new opt-in code and other merged improvements, so it is not the same artifact as the previous release.

### Measured
- The time of the complete 15-bit inference call over our own fp32.v1 call at the same 512-token rows, on the same box, in the same run: H100 0.43 to 0.50 (run 5); MI325X 0.19 to 0.30, with a stand-in recombination, one run; M3 Ultra 3.4 to 3.6, on the float unit, untuned.

## 0.8.28 (published 2026-09-29)

- Fix binary `LabelBinarizer.inverse_transform` for two-column input: read within the output allocation before selecting its last column. This fixes the `x-prep-inverse-transforms/wide` verifier assertion. The correction was already committed in source but absent from the prior verifier-only wheels.
- Reuse published 0.8.27 native binaries, references and verifier code; apply only the exact Python bounds fix and version metadata, recorded in `PYTHON_PATCH.json` and checked again before publication.

## 0.8.27 (published 2026-09-29)

### Fixed
- Verification reports now fingerprint every fixture used by bundled saved-model checks, including non-base fixtures in quick/default runs. Previously these missing fingerprints could make valid reports incomparable.
- `verify --compare` compares the bundled GPU and CPU cross-check values as well as the main cell table. Missing rows, failed workers and same-answer local divergences cannot become a successful comparison. Cross-check values and execution scope are now covered by commitments.
- Comparison tolerates different scopes: shared compatible checks are compared, missing checks are listed per side, and incompatible inputs are flagged per cell without discarding unrelated matches. Actual mismatches outrank incomplete coverage.
- `verify --compare A B --json-out comparison.json` saves its result using the same output option as verification. Scope still comes from the input reports; comparison does not rerun algorithms.
- Verifier-only update of 0.8.26: algorithm code, native binaries, fixtures and references are unchanged. Existing numerical runs remain valid for that unchanged payload.

## 0.8.26 (published 2026-09-29)

### Changed
- Verifier-only wheel update of 0.8.25: algorithm Python, native binaries, fixtures and reference hashes are reused byte-for-byte. Unreleased algorithm changes above are not included.
- Bare `verify` combines inference and classical training on the base fixture; `--quick` samples the same scope, and `--all` / `--full` use all nine fixtures. Neural training is separately selected with `--neural-training`.
- Routine GPU verification includes direct CPU/GPU inference comparisons. Full cross-checks have no lane cap, run sequential batches, include forest/GBDT routes, and fail on missing comparisons. Spectral batch comparisons now receive the same held-out affinity input on both devices.
- Verifier-only publication checks every wheel member against its published PyPI base, allowing only committed verifier files and version metadata changes. Existing numerical results are retained without repeating algorithm certification.

## 0.8.25 (published 2026-09-29)

### Added
- Optional `mojolearn[verify]` and `mojolearn[numpy]` extras. The base package does not require NumPy; optional array-based APIs provide installation guidance when it is absent.
- The full verifier includes applicable batch-invariance checks and reports missing, refused and inapplicable cases separately.
- `UMAP` option parity with umap-learn: `n_components` 1 to 32, any `local_connectivity`, `metric` sqeuclidean / cosine / manhattan / chebyshev / minkowski (`metric_kwds={'p': p}`), `init` 'random' / 'pca' / an array, `a` and `b` given directly, and supervised `fit(X, y)` with `target_metric` 'categorical' or 'l2', `target_weight` and `target_n_neighbors`. `densmap=True` and a non-euclidean `output_metric` are refused by name. Default fits keep their bits.
- `numpy`-style `mojolearn.linalg.qr` modes 'reduced', 'complete', 'r' and 'raw', and `mojolearn.linalg.svd` returning (U, S, Vh); `AlternatingLeastSquares(use_cg=True)`.

### Changed
- Consolidated Apple performance work across ANN, clustering, decomposition, linear models, metrics, neighbors, preprocessing and trees. Experimental paths remain opt-in where qualification is incomplete.
- `mojolearn.linalg.qr(a)` preserves its published `mode='r'` default and R-only result. Request `mode='reduced'` explicitly for the new `(Q, R)` result. The existing TSQR R preserves its bits; its row signs can differ from the R produced alongside Q.
- `TruncatedSVD.explained_variance_` and `explained_variance_ratio_` are computed in TruncatedSVD's own binding (`tsvd_explained`) instead of through the decomposition expansion binding; the default fit no longer loads `_mojolearn_x_decomp`. The values are scikit-learn's definition as before, with a different (pinned) summation order, so their last bits may differ from the previous unreleased build.
- `mojolearn.linalg.eigh(a, UPLO="L")` reads ONE triangle of `a`, as `numpy.linalg.eigh` does: the lower (the default) or, with `UPLO="U"`, the upper triangle mirrored across the diagonal; the other triangle is never read. Through 0.8.24 it fed the whole matrix to the Jacobi, so a NON-symmetric input returned a different answer from numpy's. Symmetric inputs return the same bits as before.
- `SpectralEmbedding(eigen_tol=<float>)` sets the Lanczos tolerance (a positive float; `'auto'` is cuVS's 1e-5). `PCA(svd_solver="arpack")`, `TruncatedSVD(algorithm="arpack")`, a nonzero `tol` on either, `SpectralEmbedding(eigen_solver=...)` other than None, and `Isomap` / `LocallyLinearEmbedding(eigen_solver="arpack")` are refused by name: those solvers are not implemented, and running an exact solver under their names would be a silent substitution.

### Fixed
- Cross-platform GP binding imports and Metal barrier declarations compile consistently.
- Verification jobs propagate failures, exclude timing fields from bitwise comparisons and bound optional timing work.
- Tree-wrapper packaging records its device-free dispatch role and checks its RF/GBDT device dependencies.

## 0.8.24 (published 2026-09-27)

### Fixed
- Linux ships again. 0.8.23 published the macOS wheel only: its AMD (gfx942) build failed because the Apple left-looking Cholesky kernel was launched behind a runtime guard and so compiled into every GPU target, where its Apple matrix-unit instructions do not exist (mixture, gp, kernel_methods). The launch is now compile-time gated (`cholesky/checks/potrf.mojo`); no bit moves on any column. Every binding changed since 0.8.22 cross-compiles for gfx942 (32 of 32). Linux users get 0.8.23's GaussianMixture and FAST-quality fixes with this release.

### Changed
- Apple GPU, IDENTICAL, same bits: the matrix-unit admission bound is exact, with a per-cell refusal in the Cholesky update; the Cholesky back solve stages operands ahead of the chain; ARIMA's forward-difference gradient runs in one stacked evaluation.

## 0.8.23 (published 2026-09-26)

### Fixed
- `GaussianMixture(init_params="kmeans")` seeds its k-means with the classic greedy k-means++ (scikit-learn's `KMeans` default) instead of cuVS's k-means|| (DEVIATION 3133). On few-valued data the k-means|| start left one cluster with most rows beside clusters of 1 to 7 rows, and the fit scored far below scikit-learn: on 20 taxi windows of 2,000 rows (10 offsets x 2 seeds) the median held-out mean log-likelihood gap to scikit-learn 1.7.2 went from -4240 to -356 (IDENTICAL) and from -5320 to -1.9 (FAST), and scikit-learn scored higher in 10 of 17 comparable fits instead of 17 of 18. IDENTICAL bits move for every `init_params="kmeans"` fit, on every column (`gmm`, `gmm-sample`, `par-gmm`); `init_params="random"` is unchanged.
- `MOJOLEARN_VENDOR=cpu` selects the CPU path on macOS. The macOS wheel returned before reading it, so through 0.8.22 a Mac asking for the CPU silently got the Metal set; it now loads the CPU-only bindings (`python/mojolearn/_backend.py`), whose results equal the Metal IDENTICAL fits bit for bit (KMeans, LinearRegression, RandomForest checked).

### Changed
- FAST keeps the reference quality: UMAP's spectral initialization solves to the reference tolerance again, and Lossguide grows best-first one leaf at a time again (the 16-leaf batch cost quality). FAST ARIMA uses the serial Kalman filter by default.
- Apple GPU, IDENTICAL, same bits: the transposed GEMM on the simdgroup matrix unit where the window admission holds, skinny GEMM shapes on split-K, Lanczos restarts on the device, the spectral kNN graph built on the device, the SVC/SVR block solve, ARIMA's Kalman loop at the state dimension, a left-looking Cholesky, IVF-Flat search in one launch, and DBSCAN and k-means++ schedules.

## 0.8.22 (published 2026-09-26)

### Changed
- The first release of the split Linux packages described under 0.8.21 (`mojolearn`, `mojolearn-nvidia`, `mojolearn-amd`; `pip install mojolearn` installs all three). 0.8.21 published the macOS wheel only: its Linux set was refused before upload because the two plugins carried two platform tags (`manylinux_2_34` and `manylinux_2_35`) and the core one. All three now carry the core's `manylinux_2_35_x86_64` alone (`packaging/linux/audit.sh`). No native library changed from 0.8.21.

## 0.8.21 (published 2026-09-26)

### Changed
- Linux ships as three PyPI packages: `mojolearn` (Python, the CPU bindings and the MAX runtime), `mojolearn-nvidia` (the CUDA sets) and `mojolearn-amd` (the HIP set). `pip install mojolearn` installs all three at the same version, so the install command does not change. The GPU code is byte for byte the combined wheel's, installed at the same paths (`python/mojolearn/gpu_plugins.py`). macOS stays one wheel.
- Apple GPU, IDENTICAL: the attention forward's scores and context and the backward's `dy` chain run on the simdgroup matrix unit. On the M4 the matrix multiply-accumulate equals the FMA chain on every cell probed (4.19M cells over 9 operand kinds, including products and partial sums straddling 2^-126), so the matrix chain is the attention chain; the causal diagonal keeps the scalar chain. Byte LM forward attention 127 to 85 ms per kernel at 1 x 2048, d768; per-step witnesses equal the shipped build's (`-D MOJOLEARN_ATTN_NO_APPLE_MMA` reverts).

## 0.8.20 (published 2026-09-26)

### Changed
- IDENTICAL arithmetic no longer depends on whether the compiler contracts a multiply into the add that follows it. Every such pair is written either as an explicit fused multiply-add or as a pinned product that no backend can fuse (`pinned_mul_f32` / `pinned_mul_f64` in `checks/numerics.mojo`: a fence on CPUs, `mul.rn` on NVIDIA, `v_mul` on AMD, an unflagged `fma(a, b, -0)` on Apple), and `tools/contraction_census.py` names any source line whose fused operations change between the default build and `--fp-mode contract=off`. The bits are 0.8.19's: 209 lanes, three fixtures each, equal to the 0.8.19 Metal, CUDA and HIP columns on Apple and CPU (default and `contract=off`, 627 of 627), on an NVIDIA L40S (621 of 621) and on an AMD MI300X (621 of 621).
- Apple GPU, IDENTICAL: the transposed GEMM is threadgroup-tiled, the tuned GEMM runs admitted windows on the simdgroup matrix unit (whose fp32 8x8x8 multiply-accumulate was shown to be the same ascending FMA chain), the Gram split-K and the quasi-Newton steps read their operands coalesced, and the byte language model's embedding and head weights are views of the flat parameters (less memory, same step). Same bits: the byte LM step witnesses equal on the M4, an H100 and an MI300X.
- Apple GPU, FAST (trees and classical, which do not promise identical bits): RandomForest and ExtraTrees histogram and split passes, SVC and SVR working sets, ARIMA (batched L-BFGS, the Kalman filter in parallel over time), UMAP's spectral initialization, IVF-Flat search and training, k-means++ seeding, DBSCAN, HDBSCAN and AgglomerativeClustering (Boruvka minimum spanning tree without the dense graph), Cholesky, Holt-Winters and the quasi-Newton gradient.
- Linux IDENTICAL CUDA sets (sm_89, sm_90a) ship machine code: every IDENTICAL kernel is compiled at build time by a pinned ptxas (CUDA 12.5.82) with `--fmad=false` and stored as an LZ4-compressed fatbin in place of its PTX (`packaging/linux/cubin_contract.py`), so the user's driver no longer JIT-compiles them. The toolkit is 12.5 on purpose: CUDA 13 binaries would need a 580 driver even under MAX's `MODULAR_NVPTX_COMPILER_PATH` escape, 12.5 ones do not, so the driver floor is unchanged. On 0.8.19 the whole release column ran with the driver JIT disabled on an RTX 4090 and an H100 (driver 580) and an RTX 2000 Ada (driver 570), with the same bits as the recorded Apple, AMD and NVIDIA columns (`bench/results/nvidia_fatbin_2026-09-26/`). The wheel audit refuses IDENTICAL CUDA PTX outside a small JIT-invariant exception.

## 0.8.19 (published 2026-09-25)

### Changed
- NVIDIA (sm_90a) training takes 30.7 s per optimizer step at the GPT-3 Small shape on one H100, down from 38.8 s, with the same bits (`bench/results/nvidia_step_time_2026-09-25/`). Three NVIDIA-only changes: GEMM window admission (a 16-deep window whose staged operands provably cannot produce a subnormal step result runs the bare `fma.rn`, which is then the contract step exactly; every other window keeps the two-instruction step; `-D MOJOLEARN_GEMM_NO_WINDOW_ADMIT=1` reverts); a 128x64 kpack GEMM tile under a 512-thread launch bound (a schedule: every cell's chain, leaves and fold are unchanged; `-D MOJOLEARN_GEMM_NO_KPACK_NARROW=1` reverts); and launch bounds on the attention forward (1024) and dq (768) kernels, register allocation only (`-D MOJOLEARN_ATTN_NO_LAUNCH_BOUND=1` reverts). Every other column declares 1024 on those two attention kernels.
- AMD (gfx942) training takes 29.1 s per optimizer step at the same shape on one MI300X, down from 32.3 s in 0.8.18, with the same bits (`bench/results/amd_step_time_2026-09-24/`, "Pass 2"). The matrix-core GEMM applies the same exact-admission argument per window: where the block's staged operands prove every accumulator stays a multiple of 2^-126, the MFMA step alone is the contract step and the product by one is not issued (AMD only; `-D MOJOLEARN_GEMM_MFMA_NO_ADMIT=1` reverts). The AMD attention kernels on the matrix cores are not in this release; they stay off by default until their 16x16x1 step is explained.
- Every column: the embedding backward's run-start prefix sum runs in one block of 256 threads instead of one thread. Integer addition is exact, so every word equals the serial kernel's (`-D MOJOLEARN_EMB_SERIAL_RUN_BEGIN=1` reverts).
- Proofs of the merged source, built from source on each box (`bench/results/release_0819_proofs_2026-09-25/`): on a Hot Aisle MI300X and on a RunPod H100, the replays of steps 101 to 103 and 1999 to 2000 from the run's checkpoints equal the H100 chain line by line (state digests abc8b816b5c3fb15, a9421f91b947f82c, fcdb48b8ab51f2ef, dcb05e4e668a81e1, 0e39ed2bfe9bcbae; gradients, the 64 losses and the learning-rate bits); the T3-shape GEMM hashes equal the VALU kernels on AMD (64 of 64 lines over six operand kinds) and 0.8.18's NVIDIA GEMM on NVIDIA (72 of 72), the NVIDIA admission sabotage differs on 12 lines, and the 64 AMD lines equal the NVIDIA ones hash for hash; the GEMM device, backward and workspace checks are green on both; 181 of the 201 GEMM-reaching identity lanes read IDENTICAL on each vendor (6,813 cell parts) and none divergent, with the same 20 refused on both for bindings the boxes did not build. Apple: the changed kernels compile to AIR for apple-m4 on a Linux host; no Apple GPU ran for this release.

## 0.8.18 (published 2026-09-25)

### Changed
- AMD (gfx942) training is about 4.4 times faster per optimizer step at the GPT-3 Small shape, with the same bits. On a Hot Aisle MI300X one optimizer step of 64 shards (batch 4, length 2048, 162,147,840 parameters) went from 141.0 s to 32.3 s (`bench/results/amd_step_time_2026-09-24/`): the two IDENTICAL GEMM kernels declare their real 256-thread launch size so the gfx942 backend no longer spills the 128x128 register tile; the tuned GEMM calls run on the matrix cores (`v_mfma_f32_32x32x1f32`, one product per step, the flush spelled as a product by one) with a grouped launch; the AMD leaf-split dispatch; `ftz` spelled as one class compare in AMD device code; and the NVIDIA attention block map as AMD's default. Every replayed optimizer step from the run's checkpoints (steps 101 to 103 and 1999 to 2000) equals the H100 chain line by line on state, gradient, the 64 losses and the learning-rate bits; 181 of the 201 GEMM-reaching identity lanes read IDENTICAL on AMD against the shipped references and none divergent (20 refused for bindings the box did not build). The GEMM launch bound is the one change that reaches NVIDIA binaries (`.maxntid 256` on sm_89 and sm_90a); Apple carries no bound. The NVIDIA and AMD release columns and a two-step replay against the live chain on each vendor gate this release.

## 0.8.17 (published 2026-09-24)

### Fixed
- The live cross-vendor worker runs on Python 3.10 and 3.11 from the wheel. `ParallelByteLanguageModelTrainer.fold_export`, `cross_vendor.state_hash`, the worker's parameter count and its shard gradient views called `memoryview` on the package's own `Array`, which cannot export the buffer protocol below Python 3.12 (`TypeError: memoryview: a bytes-like object is required, not 'Array'`, seen on a Python 3.11 H100 box on 2026-09-23). They read through `_buffer.flat_bytes`, which works on every supported Python. No arithmetic changed; the native libraries are the 0.8.16 bytes.

## 0.8.16 (published 2026-09-23)

### Fixed
- Float16 safetensors checkpoints load on Python 3.10 and 3.11. `memoryview.cast("e")` exists only from Python 3.12; the F16 bytes are now copied as they are and widened from their bits on every version, the same bits as before (subnormal, negative zero and scalar tensors checked). Every F16 checkpoint read on 3.10 and 3.11 in 0.8.15 raised `memoryview: destination format must be a native single character format`.
- `tools/lm_segment.py`: an expected chain line written before chain lines named their hash scheme is compared as the first scheme (`sha256.v1`), and the recipe names the scheme a run hashes under, so a segment replayed on another vendor is held to the recorded digests rather than to the label.
- Loading a native binding no longer leaves `PYTHONEXECUTABLE`, `PYTHONPATH` and `MOJO_PYTHON_LIBRARY` set in the process environment. The bundled runtime sets them in the C environ when a binding loads, so a child interpreter started with `sys.executable` could lose its virtual environment (seen on Python 3.11: no NumPy in the child). Every binding load now restores the three variables as it found them, through the C environ.
- The Python test suite runs on Python 3.10 and 3.11 (`bench/results/python_versions_2026-09-23`): `bytes(Array)`, a `math.fma` use and two test fixtures that relied on Python 3.12 or 3.13 behavior are fixed, and the tools tests skip rather than abort without optional packages.

### Changed
- Native libraries rebuilt from source.

## 0.8.15 (published 2026-09-22)

### Fixed
- AMD gfx942 builds are byte-reproducible: the GEMM and Holt-Winters kernels compute their index arithmetic with unsigned division and loop counters, so repeated builds of the same source produce the same AMD binaries (23 of 23 identical bindings across six clean builds). No floating-point operation or order changed; NVIDIA binaries are unchanged.

### Changed
- Native libraries rebuilt from source.

### Added
- `tools/lm_segment.py`: one segment of a checkpoint-to-checkpoint language-model run on any box. A recipe (shape, K shards, optimizer, a learning-rate table of float32 bits, the token stream's identity) never changes between segments; steps are numbered globally; every step writes a hash-chained line (state, summed gradient, losses, learning-rate bits); checkpoints stream in the `mojolearn.byte-lm-stream.v1` format on a cadence, at a boundary minus two and at the end, pinned in a manifest and PUT to presigned URLs as written; `--expect-chain` holds a run to another run's chain step for step and stops on the first difference (route B against route A, an arrival replay against the sender); `--zero-moments` is the negative control; `compare` and `manifests` hold chains and checkpoints across runs. Verified on the M4 at a small shape: three segments, a second route from the first route's checkpoints, an arrival replay, the control failing and a wrong recipe refused.
- `ParallelByteLanguageModelTrainer.set_lr` (native `byte_lm_parallel_set_lr`): the learning rate every replica uses at its next update, for a per-step schedule; held bit for bit equal to a fresh open at that rate. `export_raw`: the four state arrays without the per-element admission pass, for hashing and checkpoints at scale.
- `mojolearn.cross_vendor` chained protocol (`--chained`): contiguous shard blocks, one gradient per worker on the wire instead of one per shard, the same bits as the gathered fold and the one-process column; `ordered_fold(..., prefix=)` and `fold_pair` with a vectorized NumPy spelling held equal to the pure-Python one; `Worker(lr_for_step=)`.
- `tools/fineweb_tokens.py`: FineWeb-Edu parquet shards (or `fineweb_text.py` text) to one pinned `mojolearn.byte-lm.tokens.v1` stream through the pinned vocabulary, one document per row, streamed, with a held-out tail range.
- The GPT-3 Small run's token stream is in the R2 dataset store: FineWeb-Edu shards 000 to 003 and 013 through the pinned vocabulary, 3.11B ids in seven pinned parts, produced byte-identically on three CPUs (`bench/results/fineweb_tokens_2026-09-22`).
- `ParallelByteLanguageModelTrainer.fold_reset`, `shard_gradient_fold`, `fold_add` and `fold_export` (native `byte_lm_parallel_fold_*`): a live worker's block of the ordered fold on its own device with the kernel `train_step` uses; the chained `cross_vendor` worker uses them when the binding has them, so no gradient is downloaded per shard and the fold costs milliseconds instead of the 184 s a host fold cost at 162M parameters. The coordinator's per-step record carries phase timings (gradients in, each worker's fold round trip, apply, the step).
- `tools/lm_segment.py --live-role coordinator|worker`: the multi-vendor segment inside the segment runner, writing the same chain lines and checkpoints as a one-box segment; `tools/lm_segment_body.sh`, `tools/lm_segment_leg.py` (renders a segment's leg body and mints its presigned URLs), `tools/lm_live_leg.sh` and `tools/lm_live_link.sh` (two rented boxes joined through an ssh tunnel), `tools/lm_run_driver.py` (every segment of every route in dependency order, with a ledger, the halt rule, a GPU-type walk and an AMD provider walk that waits for capacity). Chain lines name their hash scheme (`sliced-sha256-8.v2`: eight slices hashed in threads, about five times faster than one sha256 at this size) and compare only under one scheme. `tools/do_extra_leg.sh --size --region`.
- `tools/gemm_remote_leg.sh` and `tools/do_extra_leg.sh` take `--segment-lease N --dollar-cap USD`: a lease above one hour, named, and refused unless its worst case at the box's own hourly price is under the cap (RunPod: `costPerHr` after the create, the pod terminated on refusal; DigitalOcean: `price_hourly` from the sizes API before the create). `--minutes` above 60 stays refused.

## 0.8.14 (published 2026-09-22)

### Changed
- `ExponentialSmoothing` takes `initialization_method`, default `"estimated"`: the initial level, trend and seasonal states are fitted jointly with the smoothing parameters. `"heuristic"` (alias `"cuml"`) is the 0.8.13 fit, and saved models without the field load as `"heuristic"`.
- `GradientBoosting` trains small IDENTICAL pools, and pools of one-border columns, on the CPU host route with the same bits.
- Native libraries rebuilt from source, including ordered resident forest inference on every GPU vendor, per-vendor exact random forest training kernels and a parallel Holt-Winters fit kernel.

### Fixed
- Random forest `fit` no longer hangs on NaN in `X`; the tree family refuses NaN and infinite inputs with a `ValueError` naming them.
- `KMeans`, `DBSCAN` and `KernelDensity` refuse NaN and infinite inputs at `fit`, and `Embedding` refuses non-integer ids.
- Classical estimators have `get_params` and work with `clone` and `cross_val_score`; `mojolearn.Array` converts through `__array__`; `import mojolearn.metrics` works; `SVC` accepts string labels.
- `GradientBoostingRegressor` targets and the scalers accept nested Python lists.
- `LanguageModelHostTrainer` defaults `weight_decay` to 0.01, like the GPU trainer.
- The GreedyLogSum border penalty uses the portable logarithm, so borders near a tie agree across platforms.
- `python -m mojolearn verify` with no card runs the quick check instead of ending with no reference.

## 0.8.13 (published 2026-09-21)

### Fixed
- Quantile regression, extra trees and random forest `predict` and `predict_proba` no longer read Python objects after releasing the interpreter lock, which could crash the process.

## 0.8.12 (published 2026-09-21)

### Added
- Experimental live cross-vendor training (`mojolearn.cross_vendor`). GPUs from different vendors, in different machines, train one language model together, and every replica holds the same bits after every step, checked by a hash of each worker's full training state.
- `ParallelByteLanguageModelTrainer.shard_gradient` and `apply_gradient`.

### Fixed
- Apple language-model training with two or more blocks no longer aborts at small batch times length.

### Changed
- Native libraries rebuilt from source, including exact GPT backward fusions on NVIDIA and AMD and grouped symmetric-tree inference launches.
- Updated research preprint.

## 0.8.11 (published 2026-09-21)

### Added
- The research preprint ships in both platform wheels and is linked from the README.

Documentation-only release. Numerical code, reference data and native libraries are unchanged from 0.8.10.

## 0.8.10 (published 2026-09-20)

### Added
- Cross-validation accepts explicit Metal `devices=(0,)`.
- Parallel causal language models can assign every layer to Metal device 0.

### Changed
- `verify --par all` runs all fixtures by default, and every lane and fixture must carry its own placement witness.
- Parallel estimators with serialization must produce actual model bytes, and incomplete records are rejected.

### Fixed
- Parallel workers set native device counts to their own visible device group.
- Parallel ARIMA keeps the caller's trend configuration and saved-model metadata.
- The causal-language-model batch verifier closes its workers on success and failure.

## 0.8.9 (published 2026-09-20)

### Added
- CPU-only installs can train. Gradient boosting supports regression, classification, multiclass and ranking fits on the CPU, including bootstrap sampling and score noise.
- `LinearSVC`, `LinearSVR`, `QNRegressor` and the `mojolearn.svm` namespace.
- `SpectralEmbedding` and `manifold.spectral_embedding`.
- CatBoost-style boosting defaults, ordered boosting, seven border selection methods and quantile starting constants.
- Random Forest and Extra Trees select resident parallel-groves inference automatically in FAST mode.

### Fixed
- CPU HDBSCAN no longer produces NaN distances from a temporary-buffer lifetime error.
- GPU held-out loss curves, early stopping and model shrinking agree with the CPU when average boosting is disabled.

## 0.8.8 (published 2026-09-19)

### Fixed
- CPU replay of GPU-written CTR models no longer erases the recorded GPU model-byte reference.

### Changed
- Python and reference patches can reuse a published wheel's native libraries when their compile inputs are unchanged. Native binaries are the same as 0.8.7.

## 0.8.7 (published 2026-09-18)

Version 0.8.6 was prepared but never published. Its changes ship here.

### Added
- `python -m mojolearn verify --all`, `--self-test` and `--json`. Users can check an installed wheel against shipped reference hashes, watch the verifier fail on a deliberately perturbed input, and export per-cell evidence. See docs/VERIFY.md.
- `python -m mojolearn identity`, which diffs a local run against the Apple, NVIDIA and AMD columns shipped in the wheel.
- Every CPU host binding ships in both wheels, so a CPU-only install can verify many more lanes.
- Public CPU inference from GPU-saved models for most estimators, including k-means, DBSCAN, agglomerative and spectral clustering, neighbors, kernel density, Gaussian processes, Gaussian mixtures, HDBSCAN, isolation forest, ARIMA, Holt-Winters, UMAP, PCA, scalers, linear and kernel models, SVMs, IVF indexes, embeddings, Cholesky, gradient boosting with CTR tables, and the MLP, Transformer, Mamba and Samba blocks. `mojolearn.host_model(path)` loads any saved model on a CPU.
- Incremental CPU decoding with `allocate_state`, a carried state and `step`, bitwise equal to a full forward pass.
- Low-bit inference weights. Every inference class accepts bf16 or int8 packed weights through `mojolearn.lowbit.pack` and computes the same bits as the fp32 block on the materialized weights. int8 GEMM uses NVIDIA and AMD integer matrix units.
- `TransformerBlock` options for common decoder families (RoPE variants, biases, norm types, MLP types, QK norm, attention softcap).
- Experimental checkpoint loader `mojolearn.models.CausalLM.load` for Hugging Face `config.json` and `.safetensors` checkpoints, plus `models.Tokenizer.from_pretrained` for byte-level BPE families.
- `GaussianProcessClassifier`, GP kernel hyperparameter optimization, `GaussianProcessRegressor(normalize_y=True)` and `sample_y`.
- `GaussianMixture.sample`, `KMeans.transform`, `KMeans` save and load, `IVFIndex.extend`, `SpectralClustering.predict`.
- HDBSCAN `approximate_predict`, `membership_vector` and `all_points_membership_vectors`.
- ARIMA exogenous regressors.
- Ranking losses `QueryRMSE`, `PairLogit` and `YetiRank` for `GradientBoosting`, with `group_id` and explicit pairs.
- `SVC(kernel='poly')`, weighted `score` on tree estimators, weighted `accuracy_score` and `r2_score`, and `metrics.fowlkes_mallows_score`.
- `BpeTokenizer.encode_batch`, `decode_batch` and `decode_bytes_batch`.
- The bootstrap, permutation test, Monte Carlo integration and `kpss_test` work on a CPU-only install.

### Changed
- `GPT2Tokenizer` is renamed `BpeTokenizer`. The old name remains as a deprecated alias.
- `verify --all` reports INCOMPLETE and exits 4 when any part was refused. Only a run with nothing refused reads VERIFIED.
- `UMAP.transform` no longer depends on the query batch. A batch of N rows returns the same bytes as N single-row calls. Recorded UMAP transform outputs change.
- `GradientBoosting(l2_leaf_reg=None)` is the new default and takes each loss's own default.
- The README states Apple silicon support up front, and the Apple tree speed ratio was withdrawn.

### Removed
- The GPT-2 vocabulary and reference data. Tokenizers load a vocabulary the user supplies.

## 0.8.5 (published 2026-09-14)

### Fixed
- `ExperimentalTwoLevelFeatureFreq` returns the same predictions on every GPU vendor. Its histogram accumulator was undersized.
- Linux and macOS wheel packaging regressions for the CPU training binding.

### Changed
- AMD GEMM uses a new staging schedule with unchanged bits.

## 0.8.4 (published 2026-09-13)

### Added
- CPU training for the byte-level language model (`LanguageModelHostTrainer`) in both wheels, bitwise identical to the GPU.
- The language model's initialization is a pinned function of the parameter index, so seed, corpus and config determine the trained bits.

### Changed
- Shorter neural training steps on NVIDIA and AMD than in 0.8.3, with no bit changed (GEMM staging, attention exp stash, leaner step glue).
- Gradient boosting under IDENTICAL partitions leaves on the device on every vendor.

### Fixed
- A GPU-resident array passed to an estimator is refused with a clear error naming its type and device.

## 0.8.3 (published 2026-09-11)

### Fixed
- `SVC` and `SVR` fits with more than 512 training rows no longer fail on NVIDIA GPUs.
- IDENTICAL `LinearRegression` handles badly scaled designs. The eigensolver no longer overflows, and the rank cutoff is relative.

## 0.8.2 (published 2026-09-11)

### Fixed
- IDENTICAL gradient boosting on AMD GPUs. Histogram kernels could skip a block-wide sync, so fits on tied data could differ between runs and from other vendors.

## 0.8.1 (published 2026-09-11)

### Fixed
- Buffer conversions no longer fail in a process that also imports cuML.

## 0.8.0 (published 2026-09-10)

### Changed
- Only the tree families (GBDT, Random Forest, Extra Trees) ship the `fast` and `deterministic` tiers. Every other estimator is `identical` only and refuses other tiers by name.
- Estimators return `mojolearn.Array`, and NumPy is no longer a runtime dependency. `numpy.asarray(result)` gives a zero-copy view.

### Added
- Optional GPU `parallel_groves` prediction for Random Forest and Extra Trees.
- Random Forest `class_weight`, per-tree GBDT feature sampling and minimum child Hessian for Newton growth.
- GBDT classifier and regressor adapters and scikit-learn-style parameter and scoring protocols.
- GPU metrics (regression errors, classification scores, log loss, ROC AUC, precision-recall curves).
- GPU `StandardScaler`, `MinMaxScaler` and serial `cross_val_score`.
- `LanguageModelConfig` and `LanguageModelTrainer` with configurable layers and vocabularies and resident training sessions.
- IVF selection through k=1024.

## 0.7.0 (published 2026-09-09)

Version 0.6.1 was prepared but never published. Its changes ship here.

### Added
- One Linux x86-64 wheel carrying CUDA sm_89, CUDA sm_90 and HIP gfx942.

### Changed
- The identical path no longer calls the host C library, so every host computes the same bits.

### Fixed
- Mamba-3 DETERMINISTIC mode on CUDA uses the stable small-dt softplus.

## 0.6.0 (published 2026-09-06)

### Added
- `UMAP.transform` for unseen samples against a fitted model.

### Changed
- UMAP stores its fuzzy graph in CSR form.
- Binding compilation uses two workers by default, configurable with `MOJOLEARN_COMPILE_JOBS`.
- The identical path's last host libm calls were replaced with portable implementations.

## 0.5.0 (published 2026-09-05)

### Added
- macOS arm64 wheel with 15 native extensions in all three modes.
- `UMAP.fit` and `fit_transform` for dense Euclidean input with 2D and 3D embeddings.
- Wheel admission checks for contents, digests, platform tags and native extensions.

### Changed
- Documentation consolidated around one roadmap, support matrix (SUPPORT_MATRIX.md), verification guide and numerical contracts.

## 0.4.0 (unreleased 2026-09-02)

Prepared but never published to PyPI. Its contents shipped in 0.5.0.

### Added
- Mamba 1, 2 and 3 and Transformer forward and backward with Python bindings.
- Wider cross-vendor identity coverage across classical ML, linear algebra, trees, sequence models and training.
- The 15-extension packaging surface and stricter release checks.

## Earlier releases

Versions 0.1.0 through 0.3.1 established the Mojo GPU implementation, Python packaging and initial Apple, AMD and NVIDIA support. 0.3.0 is yanked on PyPI because its Linux wheel required AVX-512; use 0.3.1 or later.
