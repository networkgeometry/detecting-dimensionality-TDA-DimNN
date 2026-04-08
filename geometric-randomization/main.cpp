#include <iostream>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include "geometric_randomization.h"
#include <string_view>

void print_usage()
{
    constexpr std::string_view message = R"""(
NAME
  geometric_randomization -- a program to generate randomized graph as a S^D model
SYNOPSIS
  geometric_randomization [options]
DESCRIPTION
  [description here, format of input filename]
  )""";
    std::cout << message << std::endl;
}


void print_help()
{
    constexpr std::string_view help = R"""(
The following options are available:
  -b [VALUE]     Specifies the value for parameter beta.
  -h             Print this message on screen and exit.
  -s [SEED]      Program uses a custom seed for the random number generator. Default: EPOCH.
  -d [DIMENSION] Specify model's dimension (S^D).
  -v             Save generated nodes' coordinates to file. 
  -i             Path to the input network.
  -o             Path to the output randomized network.
  )""";
    std::cout << help << std::endl;
}


bool parse_options(int argc, char *argv[], geometric_randomization &gr)
{
    if (argc == 1)
    {
        print_usage();
        print_help();
        return false;
    }

    int opt;
    while ((opt = getopt(argc, argv, "b:ho:s:d:vi:o:")) != -1)
    {
        switch (opt)
        {

        case 'b':
            gr.BETA = std::stod(optarg);
            break;

        case 'h':
            print_usage();
            print_help();
            return false;

        case 's':
            gr.SEED = std::stoi(optarg);
            break;

        case 'd':
            gr.DIMENSION = std::stoi(optarg);
            break;

        case 'v':
            gr.IS_SAVE_COORDINATES = true;
            break;

        case 'i':
            gr.INPUT_EDGELIST_FILENAME = optarg;
            break;

        case 'o':
            gr.OUTPUT_EDGELIST_FILENAME = optarg;
            break;
        
        default:
            print_usage();
            print_help();
            return false;
        }
    }
    return true;
}


int main(int argc, char *argv[])
{
    geometric_randomization gr;

    if (parse_options(argc, argv, gr))
    {
        std::cout << "gr.INPUT_EDGELIST_FILENAME = " << gr.INPUT_EDGELIST_FILENAME << std::endl;
        std::cout << "gr.OUTPUT_EDGELIST_FILENAME = " << gr.OUTPUT_EDGELIST_FILENAME << std::endl;
        gr.run();
    }

    return 0;
}