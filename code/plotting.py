import numpy as np
import numpy.typing as npt
import os
import matplotlib.pyplot as plt

def read_error(path: str) -> npt.NDArray[np.float64]:
    errors: list[float] = []

    with open(path, "r") as f:
        f.readline()
        f.readline()

        while (l := f.readline()) != "":
            errors.append(float(l))

    return np.asarray(errors)

if __name__ == "__main__":
    project_root = os.path.dirname(os.path.abspath(__file__))

    thresh = np.linspace(0.1, 2., 20)

    plt.figure()

    paths = ["home_made_reconstruction_error.txt", "fountain-p11_reconstruction_error.txt", "herzjesu_dense_reconstruction_error.txt"]
    names = ["Custom Blender scene", "Fountain-P11", "Herz-Jesu-P8"]

    for path, name in zip(paths, names):

        errors = read_error(os.path.join(project_root, "..",  "..", "..", path))

        corrects = [
            np.count_nonzero(errors < t*0.01) / len(errors) for t in thresh
        ]

        plt.plot(thresh, corrects, marker=".", label=name)

    plt.xticks(thresh[1::2])

    plt.xlabel("Error % threshold")
    plt.ylabel("Correct %")

    plt.grid(color="#dddddd")
    plt.legend()

    plt.savefig("error_graph.svg")

    plt.show()