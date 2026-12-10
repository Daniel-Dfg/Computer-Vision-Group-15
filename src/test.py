from cpp_emvs import add, test_print_ndarray
# from cpp.emvs_module import test_print_ndarray, add

if __name__ == "__main__":
    print(add(1, 3))
    # print(add(1, 2))
    test_print_ndarray()

    import os
    print(os.path.dirname(os.path.abspath(__file__)))