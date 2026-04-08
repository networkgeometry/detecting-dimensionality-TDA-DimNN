#include <iostream>
#include <sstream>
#include <fstream>
#include <algorithm>
#include <cmath>

#include "geometric_randomization.h"

void geometric_randomization::run()
{
    engine.seed(SEED);
    load_edgelist();
    assign_random_coordinates();
    randomize();
}

void geometric_randomization::assign_random_coordinates()
{
    if (DIMENSION == 1)
    {
        for (int v = 0; v < nb_vertices; v++)
            theta.push_back(2 * PI * uniform_01(engine));
    }
    else
    {
        const auto R = compute_radius(DIMENSION, nb_vertices);
        for (int v = 0; v < nb_vertices; v++)
            positions.push_back(generate_random_d_vector(DIMENSION, R));
    }
}

void geometric_randomization::randomize()
{
    // Based on:
    // Starnini, M., Ortiz, E., & Serrano, M. Á. (2019).
    // Geometric randomization of real networks with prescribed degree sequence.
    // New Journal of Physics, 21(5), 053039.

    std::uniform_int_distribution<int> distrib(0, nb_edges);
    int node_i, node_j, node_l, node_m, random_ij, random_lm;
    double loglikelihood = 0, avg_loglikelihood = 0;
    std::vector<double> avg_loglikelihoods;
    int nsteps = nb_edges * nb_edges;
    int rejected_rewirings = 0;
    long int counter = 0;
    int window_size = nb_edges / 10;

    std::ofstream outfile_loglikelihood;
    outfile_loglikelihood.open("loglikelihood.txt", std::ios_base::out);

    for (int i = 0; i < nsteps; ++i)
    {
        // Choose two links at random
        do
        {
            random_ij = distrib(engine);
            random_lm = distrib(engine);
            node_i = edgelist[random_ij].first;
            node_j = edgelist[random_ij].second;
            node_l = edgelist[random_lm].first;
            node_m = edgelist[random_lm].second;
        } while (is_link_exists(node_i, node_l) || is_link_exists(node_j, node_m) || (node_i == node_l) || (node_j == node_m));

        double theta_ij = get_distance(node_i, node_j);
        double theta_lm = get_distance(node_l, node_m);
        double theta_il = get_distance(node_i, node_l);
        double theta_jm = get_distance(node_j, node_m);

        // Compute probability of rewiring
        double pr = std::pow((theta_ij * theta_lm) / (theta_il * theta_jm), BETA);

        // Accept the swap with probability p_r
        if (uniform_01(engine) < pr)
        {
            edgelist[random_ij] = std::make_pair(node_i, node_l);
            edgelist[random_lm] = std::make_pair(node_j, node_m);

            if (BETA > 0)
            {
                loglikelihood += std::log(pr);

                avg_loglikelihood += loglikelihood / window_size;

                if (counter == window_size)
                {
                    // Check if plateau is reached
                    int last_n_vals = 10;
                    if (avg_loglikelihoods.size() > last_n_vals)
                    {
                        std::vector<double> last_avg_loglikelihoods(avg_loglikelihoods.end() - last_n_vals, avg_loglikelihoods.end());

                        double sum_last_ll = 0;
                        for (int q = 0; q < last_n_vals; q++)
                            sum_last_ll += last_avg_loglikelihoods[q];
                        sum_last_ll /= last_n_vals;

                        double sd_last_ll = 0;
                        for (int q = 0; q < last_n_vals; q++)
                            sd_last_ll += (last_avg_loglikelihoods[q] - sum_last_ll) * (last_avg_loglikelihoods[q] - sum_last_ll);
                        sd_last_ll /= last_n_vals;
                        sd_last_ll = std::sqrt(sd_last_ll);

                        double threshold = 50; // found by a trial-and-error method
                        if (sd_last_ll < threshold)
                        {
                            save_edgelist();
                            if (IS_SAVE_COORDINATES)
                                save_coordiantes();
                            exit(0);
                        }
                    }

                    avg_loglikelihoods.push_back(avg_loglikelihood);
                    avg_loglikelihood = 0;
                    counter = 0;
                }
            }
            else // a configuration model
            {
                if (i == nb_edges * 10)
                {
                    save_edgelist();
                    if (IS_SAVE_COORDINATES)
                        save_coordiantes();
                    exit(0);
                }
            }
            counter++;
        }
        else
        {
            rejected_rewirings++;
        }
        // std::cout << "rejected_rewirings/i = " << float(rejected_rewirings) / float(i) << std::endl;
    }
    std::cout << "Could not found plateau, saving the rewired network." << std::endl;
    save_edgelist();
    if (IS_SAVE_COORDINATES)
        save_coordiantes();
}

bool geometric_randomization::is_link_exists(int v1, int v2)
{
    if (std::find(edgelist.begin(), edgelist.end(), std::make_pair(v1, v2)) != edgelist.end())
    {
        return true;
    }
    if (std::find(edgelist.begin(), edgelist.end(), std::make_pair(v2, v1)) != edgelist.end())
    {
        return true;
    }
    return false;
}

double geometric_randomization::get_distance(int v1, int v2)
{
    if (DIMENSION == 1)
    {
        return PI - std::fabs(PI - std::fabs(theta[v1] - theta[v2]));
    }
    else
    {
        return compute_angle_d_vectors(positions[v1], positions[v2]);
    }
}

void geometric_randomization::load_edgelist()
{
    std::ifstream edgelist_file;
    std::stringstream one_line;
    int v1, v2;
    std::string full_line, name1_str, name2_str;
    std::map<std::string, int>::iterator name_it;
    nb_vertices = 0;
    nb_edges = 0;

    edgelist_file.open(INPUT_EDGELIST_FILENAME.c_str(), std::ios_base::in);
    if (!edgelist_file.is_open())
    {
        std::cerr << "Could not open file: " << INPUT_EDGELIST_FILENAME << "." << std::endl;
        std::terminate();
    }
    else
    {
        while (!edgelist_file.eof())
        {
            std::getline(edgelist_file, full_line);
            edgelist_file >> std::ws;
            one_line.str(full_line);
            one_line >> std::ws;
            one_line >> name1_str >> std::ws;
            if (name1_str == "#")
            {
                one_line.clear();
                continue;
            }
            one_line >> name2_str >> std::ws;
            one_line.clear();
            // Does not consider self-loops.
            if (name1_str != name2_str)
            {
                // Is name1 new?
                name_it = Name2Num.find(name1_str);
                if (name_it == Name2Num.end())
                {
                    // New vertex.
                    v1 = nb_vertices;
                    Name2Num[name1_str] = v1;
                    Num2Name.push_back(name1_str);
                    ++nb_vertices;
                }
                else
                {
                    // Known vertex.
                    v1 = name_it->second;
                }
                // Is name2 new?
                name_it = Name2Num.find(name2_str);
                if (name_it == Name2Num.end())
                {
                    // New vertex.
                    v2 = nb_vertices;
                    Name2Num[name2_str] = v2;
                    Num2Name.push_back(name2_str);
                    ++nb_vertices;
                }
                else
                {
                    // Known vertex.
                    v2 = name_it->second;
                }
                edgelist.push_back({v1, v2});
                ++nb_edges;
            }
        }
    }
    edgelist_file.close();
}

std::vector<double> geometric_randomization::generate_random_d_vector(int dim, const double R)
{
    std::vector<double> positions;
    positions.resize(dim + 1);
    double norm{0};
    for (auto &pos : positions)
    {
        pos = normal_01(engine);
        norm += pos * pos;
    }
    norm /= std::sqrt(norm);
    // Normalize vector
    for (auto &pos : positions)
        pos /= norm;

    // Rescale by the radius in a given dimension
    for (auto &pos : positions)
        pos *= R;
    return positions;
}

double geometric_randomization::compute_angle_d_vectors(const std::vector<double> &v1, const std::vector<double> &v2)
{
    double angle{0}, norm1{0}, norm2{0};
    for (int i = 0; i < v1.size(); ++i)
    {
        angle += v1[i] * v2[i];
        norm1 += v1[i] * v1[i];
        norm2 += v2[i] * v2[i];
    }
    norm1 /= sqrt(norm1);
    norm2 /= sqrt(norm2);

    const auto result = angle / (norm1 * norm2);
    if (std::fabs(result - 1) < NUMERICAL_ZERO)
        return 0; // the same vectors
    else
        return std::acos(result);
}

inline double geometric_randomization::compute_radius(int dim, int N) const
{
    const auto inside = N / (2 * std::pow(PI, (dim + 1) / 2.0)) * std::tgamma((dim + 1) / 2.0);
    return std::pow(inside, 1.0 / dim);
}

void geometric_randomization::save_edgelist()
{
    std::string output_edgelist = OUTPUT_EDGELIST_FILENAME;

    std::ofstream edgelist_file;
    edgelist_file.open(output_edgelist.c_str(), std::ios_base::out);

    for (auto &edge : edgelist)
    {
        edgelist_file << Num2Name[edge.first] << " " << Num2Name[edge.second] << "\n";
    }

    edgelist_file.close();
}

void geometric_randomization::save_coordiantes()
{
    std::string output_coord = OUTPUT_EDGELIST_FILENAME;

    std::ofstream coords_file;
    coords_file.open(output_coord.c_str(), std::ios_base::out);

    coords_file << "### beta: " << BETA << "\n";
    coords_file << "### D: " << DIMENSION << "\n";

    for (int i = 0; i < nb_vertices; ++i)
    {
        if (DIMENSION == 1)
        {
            coords_file << Num2Name[i] << " " << theta[i] << "\n";
        }
        else
        {
            coords_file << Num2Name[i] << " ";
            for (int j = 0; j < DIMENSION + 1; ++j)
            {
                coords_file << positions[i][j] << " ";
            }
            coords_file << "\n";
        }
    }
}