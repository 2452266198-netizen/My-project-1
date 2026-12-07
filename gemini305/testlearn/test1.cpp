#include <iostream>
#include "stereo_pair.hpp"

int main()
{
    ffs_depth::StereoPair pair;
    pair.setBaseline(0.1f);
    std::cout <<"Baseline:" <<pair.getBaseline() << std::endl;

    ffs_depth::StereoPair* ptr = &pair;
    ptr ->setBaseline(0.2f);
    std::cout <<"Baseline:" <<ptr ->getBaseline() << std::endl;
     std::cout <<"Baseline:" <<pair.getBaseline() << std::endl;
    pair.setDisparity(0.05f);
    pair.CalDepth();
    std::cout <<"Depth:" <<pair.getDepth() << std::endl;
    return 0;
}