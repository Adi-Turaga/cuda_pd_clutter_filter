SRC  ?= src/cudaPD.cu
NAME ?= clutter_filter

all:
	nvcc -ccbin /usr/bin/g++-12 -O2 -shared -Xcompiler=-fPIC $$(python3 -m pybind11 --includes) $(SRC) -lcublas -lcusolver -o "$(NAME)$$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"