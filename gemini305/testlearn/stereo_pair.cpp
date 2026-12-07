#include <iostream>
#include "stereo_pair.hpp"

namespace ffs_depth
{
    void StereoPair::setBaseline(float b)
    {
        baseline = b;
    }
    void StereoPair::setDisparity(float d)
    {
        disparity = d;
    }
    void StereoPair::CalDepth()
    {
        if (disparity == 0.0f)
        {
            std::cout << "Disparity is zero, cannot calculate depth." << std::endl;
            return;                 
        }
        depth = fx * baseline / disparity;
    }
    float StereoPair::getDepth()
    {
        return depth;
    }
    float StereoPair::getBaseline()
    {
        return baseline;
    }
    float StereoPair::getDisparity()
    {
        return disparity;           
    }
}