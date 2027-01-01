function varargout = curve_fit(varargin)
%CURVE_FIT  Fit a model to data by nonlinear least squares (SciPy's curve_fit), float32. f is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program whose first input is the data (captured with xdata's shape) and whose other inputs, any number of them, are the parameters, each a value or a vector of them; it answers the model at every point, as many values as ydata. p0 holds the parameters' values one after another; None starts each at 1, or inside its bounds. sigma: None, the errors of ydata (one, or one a point), or its covariance matrix. method None is SciPy's rule: 'lm' without bounds, 'trf' with them. Returns popt, the parameters, and pcov, their approximate covariance, (n, n), scaled by the residuals' variance unless absolute_sigma; with full_output nfev, fvec, mesg and ier too. Example: the model a x + b on x = (0, 1, 2), y = (1, 3, 5) gives popt (2, 1). SciPy's keywords ftol, xtol, gtol, maxfev, loss, f_scale and x_scale are taken. Differences from SciPy: values are float32; the Jacobian is always exact, so jac takes None only. The model, the Jacobian, their sums and the steps over the parameters are made on the library's device: xdata, ydata and p0 given as tensors on a GPU are read where they lie, and popt, pcov and full_output's fvec of such a call stay there; between its steps the library reads a few numbers of the solve (its status and counts), never the parameters. Bounds given as tensors on a GPU are checked and read where they lie (the library reads two flags of them), and so are the errors sigma, one number or one a point; whether nan_policy has a NaN to act on is found where the data lies, so 'raise' refuses without reading the data. What is read on the host, once: a sigma given as a covariance matrix (its factor is checked there), and, where nan_policy='omit' leaves points out, the data and sigma (the points left out are cut there). Raises RuntimeError when the fit does not converge, and ValueError or TypeError, in SciPy's words, for data that is not finite, a sigma that is not positive definite or has another shape, and more parameters than points with 'lm'.
%   [popt, pcov, nfev, fvec, mesg, ier] = mojolearn.optimize.curve_fit(f, xdata, ydata, p0, sigma, absolute_sigma, check_finite, bounds_lower, bounds_upper, method, jac, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     xdata: an array (F32). The data the model is measured at, as many values as the program's first input holds: (M,), or (k, M) for k predictors.
%     ydata: an array (F32). The measurements, (M,).
%     p0: an array (F32), optional. The start, (n,).
%     sigma: an array (F32), optional. The errors of ydata, one number or (M,), or its covariance matrix, (M, M). Errors given as a tensor on a GPU are read where they lie; a covariance matrix given there is read on the host, once.
%     bounds_lower: an array (F32), optional. The parameters' lower bounds, (n,), or one number for every one; None is -inf. A tensor on a GPU is checked and read where it lies.
%     bounds_upper: an array (F32), optional. The parameters' upper bounds, (n,), or one number for every one; None is inf. A tensor on a GPU is checked and read where it lies.
%     f: The model: a UserObjective whose program takes the data and the parameters and answers a vector (estimator|None, default null).
%     absolute_sigma: sigma holds the errors themselves, not only their ratios: pcov is not scaled by the residuals' variance (bool, default false).
%     check_finite: Refuse data that is not finite; None is True unless nan_policy is given (bool|None, default null).
%     method: 'lm', 'trf', 'dogbox' or None: 'lm' without bounds, 'trf' with them (str|None, default null).
%     jac: SciPy's Jacobian of the model: the exact one of the program is always used, so only None is taken (None, default null).
%     full_output: Whether nfev, fvec, mesg and ier are answered too (SciPy's infodict, mesg and ier) (bool, default false).
%     nan_policy: With check_finite None or False: 'raise' refuses a NaN in the data; 'omit' leaves out every point whose ydata or xdata holds one (the program keeps its length: such a point gets the first kept point's data and the weight 0, so the model's value at one point must not depend on the others). None leaves NaN to check_finite (str|None, default null).
%     ftol: The tolerance on the cost; None is SciPy's 1.49e-8 ('lm') or 1e-8 ('trf') (float|None, default null).
%     xtol: The tolerance on the parameters; None is SciPy's 1.49e-8 ('lm') or 1e-8 ('trf') (float|None, default null).
%     gtol: The tolerance on the gradient; None is SciPy's 0 ('lm') or 1e-8 ('trf') (float|None, default null).
%     maxfev: The most evaluations of the model; None is SciPy's 200 (n + 1) ('lm') or 100 n ('trf') (int|None, default null).
%     x_scale: Each parameter's scale: a number, one a parameter, or 'jac'; None is 1 for 'trf' and 'jac' for 'lm' (float|str|array|list|None, default null).
%     loss: least_squares' loss ('trf') (str, default "linear").
%     f_scale: The residual at which a robust loss turns from quadratic, positive (float, default 1.0).
%     numeric_mode: Numeric mode of this call: None or this library's own (the answer is the same in both) (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: popt, pcov, nfev, fvec, mesg, ier
%     popt: The parameters that minimize the sum of the squared residuals, (n,).
%     pcov: Their approximate covariance, (n, n); inf where it is not determined.
%     nfev: With full_output: the evaluations of f.
%     fvec: With full_output: f(xdata, *popt) - ydata at the points that count, divided by sigma, (M,).
%     mesg: With full_output: why the solve ended, in SciPy's words.
%     ier: With full_output: its code: leastsq's with 'lm', least_squares' status with the others.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('optimize.curve_fit'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('optimize.curve_fit', entry.spec, varargin{:});
end
