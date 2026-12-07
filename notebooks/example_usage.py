import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Overview

    This notebook shows how to use the [ratatosk](https://ygdrassil-materials.github.io/ratatosk) package to process battery charging cycle data.

    It covers some of the basics of data structures in Python and how to modify them so that you can customise parameters for processing files.

    If you encounter any problems please document by creating a new [repository issue](https://github.com/yggdrasil-materials/ratatoks/issues/new).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    We start by loading the necessary libraries.
    """)


@app.cell
def _():
    # Import modules
    from pathlib import Path
    from pkgutil import get_data
    from pprint import pprint

    import marimo as mo
    from ruamel.yaml import YAML

    from ratatosk import classes, io

    return Path, YAML, classes, get_data, io, mo, pprint


@app.cell
def _(YAML, get_data, pprint):
    # Load the packages default configuration file
    default_config = get_data(package="ratatosk", resource="default_config.yaml")
    yaml = YAML(typ="safe")
    default_config = yaml.load(default_config)
    # Inspect the configuration file
    pprint(default_config)
    return (default_config,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Explanation

    The configuration file is in [YAML](https://yaml.org/) format. When loaded in the above manner it is stored in a Python [dictionary](https://docs.python.org/3/tutorial/datastructures.html#dictionaries) which has the structure of `key: value` structure which means that you use `key`'s to view/access the `value`.

    To view the `value` associated with the `base_dir` key we index `default_config` using `[` and `]` to find key name in double quotes, in this case we would therefore look at...

    ```
    default_config["base_dir"]
    ```

    ...which is shown below.
    """)


@app.cell
def _(default_config):
    default_config["base_dir"]


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ...we see that the value associated with `base_dir` is `./` which means "the current directory". If we want to change this so that only the example files included in the `tests/resources/xls/` directory are used and we can do so by assigning new values to it. We use the `Path()` class when assigning this value because it is a function from one of Python's default libraries ([pathlib](https://docs.python.org/3/library/pathlib.html)) that makes the value stored much easier to work with directory paths.
    """)


@app.cell
def _(Path, default_config):
    default_config["base_dir"] = Path("./tests/resources/xls/")
    # Show the value which has now been modified
    default_config["base_dir"]


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The dictionary uses nesting though, so some settings such as those `theme` to use is nested in a dictionary that is the value for the `figure` key. To access this you need to refer to both keys.

    ```
    default_config["figure"]["theme"]
    ```
    """)


@app.cell
def _(default_config):
    default_config["figure"]["theme"]


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This shows how you can modify values in the configuration that is used when processing data and you should look carefully at the output above to see what the configuration options are and how they can be modified as this notebook only modifies a few variables.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The `Parameters` class

    We have loaded our configuration to a dictionary, but we now need to convert it to a `Parameters` class. Classes are another way of representing data structures and are useful because they check the "types" of all the variables. Types indicate whether a variable is a `str`ing, `int`eger, `float` (decimal), `bool`ean and so forth.

    We can use the `**` kwargs to pass the key-value pairs to `Parameters()` rather than having to provide them all individually

    ```
    parameters = Parameters(**default_config)
    ```

    The same data is held within the class and we can get a dictionary view of it using the `.model_dump()` method.

    **NB** the output is truncated by the Marimo notebook, but you can click on the `... 18 more items` to expand the output and see everything.
    """)


@app.cell
def _(classes, default_config):
    parameters = classes.Parameters(**default_config)
    parameters.model_dump()
    return (parameters,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can modify the variables in `config` too, but the syntax is slightly different now that we are working with a class rather than a dictionary. The `cores` attribute determines how many of the computers CPU cores are used to process images in parallel. We will set it to `3` instead of the default `2`.
    """)


@app.cell
def _(parameters):
    parameters.cores = 3
    parameters.cores


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    You will find now though that the "type" of variables is checked so values that are meant to be numeric can not have strings assigned to them and if we try to assign the string `"three"` to the value `parameters.cores` (which controls how many parallel processes are run), we will see a `ValidationError` because this value of `parameters.core` should be an `int` (i.e. a whole number) rather than a string.
    """)


@app.cell
def _(parameters):
    parameters.cores = "three"


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Finding Files

    [`ratatosk`](https://yggdrasil-materials.github.io/ratatosk) can take advantage of modern CPUs which have multiple cores and as a consequence can run several processes in parallel, which speeds up the time taken to analyse multiple files.

    First though a list of files to process is required. We have set to the `base_dir` to `tests/resources/xls` can can use the `io.find_files()` function to find files within this directory. This function takes two arguments `base_dir` and `file_ext` which is also one of the parameters in our `default_config` dictionary where the default value is `xlsx`.
    """)


@app.cell
def _(default_config, io):
    input_files = io.find_files(
        base_dir=default_config["base_dir"], file_ext=default_config["file_ext"]
    )
    input_files
    return (input_files,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Here we see there are two files within the `tests/resources/xls` directory...

    1. `JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx`
    2. `JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx`
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We will process the first of these.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The `Dataset` class

    [`ratatosk`](https://yggdrasil-materials.github.io/ratatosk) uses classes to store both the raw data from an input file, typically Excel `.xls[x]` and the derived variables calculated from it that are summarised in statistics, tables and plotted in figures.

    We do not "instantiate" (a fancy word for create) a new object of type `Dataset` directly. Instead we use the `io.load_data()` function, which takes two parameters.

    1. `filename` is the path to file that is to be loaded.
    2. `parameters` is an object of type `Parameters` that contains the configuration we wish to use to process the data.

    If `parameters` is not specified then a set of reasonable defaults will be loaded.

    Here we load the `test/resources/xls/JQ_MNC_3-4.5V_0.1C_B_08052026.xlsx` file (which is stored as the first item in the `input_files` list, note that indexing starts at `0` in Python) and do so using the `config`
    """)


@app.cell
def _(input_files, io, parameters):
    mnc111_dataset = io.load_data(filename=input_files[0], parameters=parameters)
    mnc111_dataset.parameters.model_dump()


if __name__ == "__main__":
    app.run()
