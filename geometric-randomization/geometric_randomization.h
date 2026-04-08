#ifndef GEOMETRIC_RANDOMIZATION_H
#define GEOMETRIC_RANDOMIZATION_H

#include <random>
#include <vector>
#include <ctime>
#include <set>
#include <map>

class geometric_randomization {
  public:
    int SEED = std::time(NULL);
    double BETA = -1;
    std::string OUTPUT_ROOTNAME = "";
    std::string INPUT_EDGELIST_FILENAME;
    std::string OUTPUT_EDGELIST_FILENAME;
    int DIMENSION = 1;
    bool IS_SAVE_COORDINATES = false;
  private:
    const double PI = 3.141592653589793238462643383279502884197;
    const double NUMERICAL_ZERO = 1e-10;   
    std::mt19937 engine;
    std::uniform_real_distribution<double> uniform_01;
    std::normal_distribution<double> normal_01;
    std::vector<std::string> Num2Name;
    std::map<std::string, int> Name2Num;

  private:
    int nb_vertices;
    int nb_edges;
    std::vector<std::pair<int, int>> edgelist;
    std::vector<double> theta;
    std::vector<double> degree;
    std::vector<std::vector<double>> positions;

  public:
    geometric_randomization() {};
    void run();
  
  private:
    void load_edgelist();
    void randomize();
    void assign_random_coordinates();
    std::vector<double> generate_random_d_vector(int dim, const double R);
    double compute_angle_d_vectors(const std::vector<double> &v1, const std::vector<double> &v2);
    inline double compute_radius(int dim, int N) const;
    bool is_link_exists(int v1, int v2);
    double get_distance(int v1, int v2);
    void save_edgelist();
    void save_coordiantes();
};

#endif // GEOMETRIC_RANDOMIZATION_H
