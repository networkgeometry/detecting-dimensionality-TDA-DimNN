# Geometric randomization of real networks

_The geometric randomization (GR) model assumes a homogeneous distribution of the nodes in a hidden similarity space and uses rewirings of the links to find configurations that maximize a connection probability akin to that of the geometric soft configuration models $S^D$._


## Usage

Compile sources
```
make
```

Run code
```
./main [beta] [dimension] <path_to_edgelist>
```


### Examples

Create a set of synthetic networks with different parameters.

```
python generate_synthetic_networks.py \
        -o [output_folder]        # Output folder path
        -b 1.5,2.5                # Beta
        -d 1,2,3,4,5,6,7,8,9,10   # Dimension
        -g 2.1,2.7,3.5            # Exponent of the hidden degree distribution
        -s 1000                   # Network size
        -m 10                     # Mean degree
        -n 5                      # Number of realizations
```

Generate synthetic networks with different beta and dimension based on the real network.

```
python generate_network_surrogates.py \
        -i [net.edge]             # Input edgelist
        -o [output_folder]        # Output folder path
        -b 1.5,2.5                # Beta
        -d 1,2,3,4,5,6,7,8,9,10   # Dimension
        -n 5                      # Number of realizations
```

## Citation

- [Starnini, M., Ortiz, E., & Serrano, M. Á. (2019). 
  Geometric randomization of real networks with prescribed degree sequence. 
  New Journal of Physics, 21(5), 053039.](https://iopscience.iop.org/article/10.1088/1367-2630/ab1e1c)
