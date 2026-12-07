#pragma once

namespace ffs_depth
{
    class StereoPair
    {
        private:
        float baseline = 0.0f;
        float disparity = 0.0f;
        float depth = 0.0f;
        float fx = 400.0f;
    
    public:
        void setBaseline(float b);
        float getBaseline();
        void setDisparity(float d);
        float getDisparity();
        void CalDepth();
        float getDepth();
        
    };
}