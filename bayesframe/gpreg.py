import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import LeaveOneOut
from sklearn.model_selection import KFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    Matern,
    RationalQuadratic,
    ExpSineSquared,
    DotProduct,
    ConstantKernel,
    WhiteKernel,
    Hyperparameter,
    Kernel,
)


def make_kernel_GP(kernel_dict, ndim, noise=True):
    """Kernel Maker.

    A function that makes a kernel for gaussian process regression.

    Parameters:
    - kernel_dict (dict): Define the kernel type along with its hyperparameters. Current kernels (and their hyperparameters) supported:
        - Matern_simple: nu (float)
        - Matern_add: nu (float)
        - Matern_nD: nu (float)
        - Matern_add_nD: nu (float)
    - ndim (int): Number of input features.
    - noise (bool): If "True", adds a WhiteKernel to the kernel.

    Returns:
    sklearn.gaussian_process.kernels: A kernel to be used for Gaussian Process Regression.
    """
    if kernel_dict["name"] == "Matern_simple":
        kernel = ConstantKernel(1.0, (1e-5, 1e5)) * Matern(
            10, (1e-5, 1e5), kernel_dict["nu"]
        )
    elif kernel_dict["name"] == "Matern_add":
        kernel = ConstantKernel(1.0, (1e-5, 1e5)) + ConstantKernel(
            1.0, (1e-5, 1e5)
        ) * Matern(10, (1e-5, 1e5), kernel_dict["nu"])
    elif kernel_dict["name"] == "Matern_nD":
        kernel = ConstantKernel(1.0, (1e-5, 1e5)) * Matern(
            [10] * ndim, (1e-5, 1e5), kernel_dict["nu"]
        )
    elif kernel_dict["name"] == "Matern_add_nD":
        kernel = ConstantKernel(1.0, (1e-5, 1e5)) + ConstantKernel(
            1.0, (1e-5, 1e5)
        ) * Matern([10] * ndim, (1e-5, 1e5), kernel_dict["nu"])
    else:
        msg = "Invalid or unsupported name encountered for kernel in kernel_dict."
        raise ValueError(msg)

    if noise == True:
        kernel += WhiteKernel()

    return kernel


class GPReg:
    """Gaussian Process Regression Performer.

    A class to perform gaussian process regression analysis on data.
    """

    def __init__(
        self,
        X=None,
        y=None,
        val_scheme=None,
        noise=True,
        verbose=False,
        kernel_dict={"name": "Matern_nD", "nu": 2.5},
    ):
        self.X = np.array(X)
        self.y = np.array(y)
        if len(self.X.shape) == 1:
            self.X = self.X.reshape(-1, 1)
        self.val_scheme = val_scheme
        self.noise = noise
        self.verbose = verbose
        self.kernel_dict = kernel_dict
        kernel = make_kernel_GP(
            kernel_dict=self.kernel_dict, ndim=self.X.shape[1], noise=self.noise
        )
        self.model = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=9, alpha=0.1, normalize_y=True
        )

        if self.verbose:
            print(f"Kernel: {kernel}")
            # print(f"alpha: {self.model.alpha_}")
            print("Fitting model ...")

        self.gpr = self.model.fit(self.X, self.y)

        if self.verbose:
            print(f"Kernel: {self.gpr.kernel_}")
            print(f"alpha: {self.gpr.alpha_}")
            print("Fitting model ...")

    def get_RMSE_oos(self, X, y):
        return np.sqrt(mean_squared_error(self.gpr.predict(X), y))

    def get_model_data(self):
        rmse, sq_err_vals, lml_vals = self.compute_RMSE()
        return {
            "kernel": self.gpr.kernel_,
            "lml": np.mean(lml_vals),
            "lml_vals": lml_vals,
            "rmse": rmse,
            "sq_err": sq_err_vals,
            "n_dp": len(self.y),
            "model": self.gpr,
        }

    def predict(self, X):
        return self.gpr.predict(X)

    def compute_RMSE(self):
        if self.val_scheme is None:
            if self.verbose:
                print(
                    f"Validation scheme given as `None`. Calculating mean squared error of prediction after fit ..."
                )
            return np.sqrt(mean_squared_error(self.gpr.predict(self.X), self.y))
        else:
            if self.val_scheme == "LeaveOneOut":
                locv = LeaveOneOut()
            elif "Fold" in self.val_scheme:
                k = int(self.val_scheme.split("-")[0])
                locv = KFold(n_splits=k)
            else:
                msg = "Invalid value encountered for validation scheme."
                raise ValueError(msg)
            if self.verbose:
                print(
                    f"Validation scheme: {self.val_scheme}. Calculating mean squared error across {locv.get_n_splits(self.y)} splits ..."
                )

            # y_true = []
            # y_pred = []
            fold_errors = []
            fold_lmls = []
            for tr_id, ts_id in locv.split(self.y):
                XTR, XTS, YTR = self.X[tr_id], self.X[ts_id], self.y[tr_id]
                y_true = self.y[ts_id]
                y_pred = self.model.fit(XTR, YTR).predict(XTS)
                fold_errors.append(mean_squared_error(y_true, y_pred))
                fold_lmls.append(self.model.log_marginal_likelihood())
            mean_mse = np.mean(fold_errors)
            return np.sqrt(mean_mse), fold_errors, fold_lmls
