import numpy as np
import pandas as pd
from .gpreg import GPReg
from itertools import combinations
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D


class GPZoo:
    """An object to build the gaussian process regression zoo from a given dataframe"""

    def __init__(
        self,
        fpath=None,
        df=None,
        target=None,
        val_scheme=None,
        bic_scheme="per_n",
        bic_type="lml",
        noise=True,
        kernel_dict={"name": "Matern_nD", "nu": 2.5},
    ):
        if fpath:
            self.df = pd.read_csv(fpath, encoding="utf-8")
        else:
            self.df = df
        self.target = [target]
        self.val_scheme = val_scheme
        self.bic_scheme = bic_scheme
        self.descriptors = list([i for i in self.df.columns if i != target])
        self.bic_type = bic_type
        self.noise = noise
        self.kernel_dict = kernel_dict

    def build_zoo(self, verbose=False):
        self.zoo = {}
        self.verbose = verbose
        for ndes in range(1, len(self.descriptors) + 1):
            for comb in combinations(self.descriptors, ndes):
                des_comb = list(comb)
                X, y = self.get_data(des_comb)
                if len(y.shape) == 2:
                    y = y.reshape(-1)
                gp = GPReg(
                    X=X,
                    y=y,
                    val_scheme=self.val_scheme,
                    noise=self.noise,
                    verbose=self.verbose,
                    kernel_dict=self.kernel_dict,
                )
                if self.verbose:
                    print(f"Getting GP model data for {des_comb} ...")
                self.zoo["_".join(des_comb)] = gp.get_model_data()

        rmse_min = min([value["rmse"] for value in self.zoo.values()])
        for key, value in self.zoo.items():
            rmse = value["rmse"]
            rmse_vals = value["sq_err"]
            lml = value["lml"]
            lml_vals = value["lml_vals"]
            n = value["n_dp"]
            fit_kernel = value["kernel"]
            k = np.sum([kernel.n_elements for kernel in fit_kernel.hyperparameters])
            self.zoo[key]["ndes"] = k
            if self.verbose:
                print(f"Calculating BIC using {self.bic_type}-based BIC equation ...")
            bics = []
            if self.bic_type == "rmse":
                for rmse_val in rmse_vals:
                    bics.append(
                        n * np.log((np.sqrt(rmse_val) / rmse_min) ** 2) + k * np.log(n)
                    )
            elif self.bic_type == "lml":
                for lml_val in lml_vals:
                    bics.append(-2 * lml_val + k * np.log(n))
            else:
                print(
                    "Invalid value encountered for bic_type in GPZoo. Possible values are `rmse` and `lml`. Defaulting to `lml`. "
                )
                for lml_val in lml_vals:
                    bics.append(-2 * lml_val + k * np.log(n))

            if self.bic_scheme == "per_n":
                self.zoo[key]["BIC"] = np.mean(bics) / n
                self.zoo[key]["BIC_std"] = np.std(bics) / n
            else:
                self.zoo[key]["BIC"] = np.mean(bics)
                self.zoo[key]["BIC_std"] = np.std(bics)

        bic_min = min([value["BIC"] for value in self.zoo.values()])
        for key, value in self.zoo.items():
            self.zoo[key]["Delta_BIC"] = value["BIC"] - bic_min

        self.make_name_suffix()
        self.check_convergence()

    def get_data(self, comb):
        if self.verbose:
            print("Getting slice of input data for combination {comb} ...")
        df = self.df[comb + self.target]
        df = df.dropna()
        return df[comb].to_numpy(), df[self.target].to_numpy()

    def make_name_suffix(self):
        self.plot_name_suffix = (
            f"| {self.target[0]} | {self.bic_type} | {self.val_scheme} | "
        )
        if self.noise == True:
            self.plot_name_suffix += "Noisy Kernel"
        else:
            self.plot_name_suffix += "No Noise"
        return self.plot_name_suffix

    def check_convergence(self):
        for v in self.zoo.values():
            for j, theta in enumerate(
                v["kernel"].theta[: (len(v["kernel"].theta) - self.noise)]
            ):
                if theta in v["kernel"].bounds[j]:
                    v["convergence"] = "red"
                else:
                    v["convergence"] = "green"

    def plot_envelope(self):
        fig, ax = plt.subplots(figsize=(8, 6))
        # plt.figure(facecolor="white", figsize=(8, 6))
        plt.style.use("default")
        ax.grid(color="grey", linewidth=0.5, linestyle="--")
        ax.set_title(f"BIC Envelope plot {self.plot_name_suffix}")
        ax.set_xlabel("# of descriptors", fontsize=14)
        ax.set_ylabel("BIC", fontsize=14)

        data = np.array(
            [
                (
                    np.sum(
                        [kernel.n_elements for kernel in v["kernel"].hyperparameters]
                    ),
                    v["BIC"],
                    v["BIC_std"],
                    v["kernel"],
                )
                for v in self.zoo.values()
            ]
        )

        for i in range(data[:, 3].shape[0]):
            for j, theta in enumerate(data[i, 3].theta[: data[i, 0] - int(self.noise)]):
                if theta in data[i, 3].bounds[j]:
                    # print(f"--- {i, j, theta, data[i, 3]} ---")
                    data[i, 3] = "red"
                    break
            if type(data[i, 3]) != str:
                data[i, 3] = "green"

        min_data = []
        for ndes in range(
            min([v["ndes"] for v in self.zoo.values()]),
            max([v["ndes"] for v in self.zoo.values()]) + 1,
        ):
            min_data.append(
                min([i for i in data[:, :3] if i[0] == ndes], key=lambda x: x[1])
            )
        min_min_data = min(min_data, key=lambda x: x[1])
        ax.set_xticks([i[0] for i in min_data])
        min_data = np.array(min_data)

        ax.scatter(*zip(*data[:, :2]), color=data[:, 3], s=50)

        ax.errorbar(
            min_data[:, 0],
            min_data[:, 1],
            yerr=min_data[:, 2],
            color="blue",
            fmt="--",
            linewidth=3,
            alpha=0.5,
        )
        ax.scatter(
            min_min_data[0],
            min_min_data[1],
            color="black",
            marker="*",
            facecolors="none",
            s=500,
            alpha=1,
            # label="Best",
        )

        ax.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="red",
                    markersize=8,
                    label="Fail",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="green",
                    markersize=8,
                    label="Pass",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="*",
                    color="w",
                    markerfacecolor="white",
                    markeredgecolor="black",
                    markersize=25,
                    label="Best",
                ),
            ],
            loc="lower right",
            fontsize=20,
        )
        plt.tight_layout()
        return fig

    def plot_CV_error(self):
        plt.figure(facecolor="white", figsize=(8, 6))
        plt.style.use("default")
        plt.grid(color="grey", linewidth=0.5, linestyle="--")
        plt.title(f"CV Error Plot {self.plot_name_suffix}")
        plt.xlabel("# of descriptors", fontsize=14)
        plt.ylabel("CV_sq_error", fontsize=14)

        data = [
            (
                np.sum([kernel.n_elements for kernel in v["kernel"].hyperparameters]),
                v["sq_err"],
            )
            for v in self.zoo.values()
        ]
        data = [[t[0], np.mean(t[1]), np.std(t[1])] for t in data]
        min_data = []
        for ndes in range(
            min([v["ndes"] for v in self.zoo.values()]),
            max([v["ndes"] for v in self.zoo.values()]) + 1,
        ):
            min_data.append(min([i for i in data if i[0] == ndes], key=lambda x: x[1]))
        min_min_data = min(min_data, key=lambda x: x[1])
        plt.xticks([i[0] for i in min_data])

        data = np.array(data)
        min_data = np.array(min_data)

        plt.scatter(data[:, 0], data[:, 1], color="green", s=50)
        plt.errorbar(
            min_data[:, 0],
            min_data[:, 1],
            yerr=min_data[:, 2],
            color="blue",
            fmt="-o",
            linewidth=3,
        )
        plt.scatter(min_min_data[0], min_min_data[1], color="red", marker="*", s=500)
        plt.tight_layout()
        return plt

    def save_data_to_csv(
        self, save_name, features_list=["BIC", "rmse", "lml", "convergence"]
    ):
        BIC_data = []
        for key, value in self.zoo.items():
            data_list = [key]
            for data_type in features_list:
                data_list.append(value[data_type])
            BIC_data.append(data_list)

        column_names = ["Key"] + features_list
        BIC_data = pd.DataFrame(BIC_data, columns=column_names)
        BIC_data.sort_values(by="BIC", inplace=True)
        BIC_data.to_csv(save_name, index=False)
