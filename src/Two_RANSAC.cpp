#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/common/transforms.h>

using PointT = pcl::PointXYZ;

class GroundSegmentationNode : public rclcpp::Node
{
public:
    GroundSegmentationNode() : Node("ground_segmentation_node")
    {
        std::string input_topic = "/rslidar_points";
        this->declare_parameter("input_topic", input_topic);
        this->get_parameter("input_topic", input_topic);
        // tilt correction parameters (degrees)
        this->declare_parameter("tilt_roll_deg",  0.063);
        this->declare_parameter("tilt_pitch_deg", -0.01);
        this->declare_parameter("tilt_yaw_deg",   0.0);
        this->get_parameter("tilt_roll_deg",  tilt_roll_deg_);
        this->get_parameter("tilt_pitch_deg", tilt_pitch_deg_);
        this->get_parameter("tilt_yaw_deg",   tilt_yaw_deg_);
        sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            input_topic,
            rclcpp::SensorDataQoS(),
            std::bind(&GroundSegmentationNode::cloudCallback,this,std::placeholders::_1));

        ground_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/ground_cloud",10);
        obstacle_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/obstacle_cloud",10);

        RCLCPP_INFO(this->get_logger(),"Ground segmentation node started");
    }

private:

    void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        pcl::PointCloud<PointT>::Ptr cloud(new pcl::PointCloud<PointT>);
        pcl::fromROSMsg(*msg,*cloud);
        if(cloud->empty()) return;
	// ---------- tilt correction ----------
        {
            double roll  = tilt_roll_deg_  * M_PI / 180.0;
            double pitch = tilt_pitch_deg_ * M_PI / 180.0;
            double yaw   = tilt_yaw_deg_   * M_PI / 180.0;

            Eigen::AngleAxisf Rx(static_cast<float>(roll),  Eigen::Vector3f::UnitX());
            Eigen::AngleAxisf Ry(static_cast<float>(pitch), Eigen::Vector3f::UnitY());
            Eigen::AngleAxisf Rz(static_cast<float>(yaw),   Eigen::Vector3f::UnitZ());

            // ZYX convention: first roll (X), then pitch (Y), then yaw (Z)
            Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
            T.block<3,3>(0,0) = (Rz * Ry * Rx).toRotationMatrix();

            pcl::PointCloud<PointT>::Ptr cloud_tilted(new pcl::PointCloud<PointT>);
            pcl::transformPointCloud(*cloud, *cloud_tilted, T);
            cloud = cloud_tilted;
        }
        // ---------- voxel downsample ----------
        pcl::PointCloud<PointT>::Ptr cloud_ds(new pcl::PointCloud<PointT>);
        pcl::VoxelGrid<PointT> voxel;
        voxel.setInputCloud(cloud);
        voxel.setLeafSize(0.05f,0.05f,0.02f);
        voxel.filter(*cloud_ds);

        // ---------- pass-through z ----------
        pcl::PointCloud<PointT>::Ptr cloud_filtered(new pcl::PointCloud<PointT>);
        pcl::PassThrough<PointT> pass;
        pass.setInputCloud(cloud_ds);
        pass.setFilterFieldName("z");
        pass.setFilterLimits(1.0, 1.50); 
        pass.filter(*cloud_filtered);
        if(cloud_filtered->empty()) return;


	pcl::RadiusOutlierRemoval<PointT> outrem;
	outrem.setInputCloud(cloud_filtered);
	outrem.setRadiusSearch(0.5);
	outrem.setMinNeighborsInRadius(2);

	pcl::PointCloud<PointT>::Ptr cloud_clean(new pcl::PointCloud<PointT>);
	outrem.filter(*cloud_clean);
        // ---------- RANSAC plane ----------
        pcl::SACSegmentation<PointT> seg;
        pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
        pcl::ModelCoefficients::Ptr coef(new pcl::ModelCoefficients);

        seg.setOptimizeCoefficients(true);
        seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
        seg.setMethodType(pcl::SAC_PROSAC);
        seg.setMaxIterations(600);
        seg.setDistanceThreshold(0.03); 
        seg.setAxis(Eigen::Vector3f(0,0,1));
        seg.setEpsAngle(4.0 * M_PI/180.0); 

        seg.setInputCloud(cloud_clean);
        seg.segment(*inliers,*coef);
        
        float a = coef->values[0];
        float b = coef->values[1];
        float c = coef->values[2];
        float d = coef->values[3];

        pcl::PointCloud<PointT>::Ptr ground(new pcl::PointCloud<PointT>);
        pcl::PointCloud<PointT>::Ptr obstacle(new pcl::PointCloud<PointT>);
	ground->reserve(cloud_clean->size());
	obstacle->reserve(cloud_clean->size());
	

        // ---------- classify points----------
        for(const auto &p : cloud_clean ->points)
        {
            float dist = fabs(a*p.x + b*p.y + c*p.z + d)/sqrt(a*a+b*b+c*c);

            if(dist < 0.025)
                ground->points.push_back(p);
            else
                obstacle->points.push_back(p);   
        }
        
        
        // ---------- RANSAC on obstacle points----------
	pcl::SACSegmentation<PointT> seg2;
	seg2.setOptimizeCoefficients(true);
	seg2.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
	seg2.setMethodType(pcl::SAC_PROSAC);
	seg2.setMaxIterations(600);
	seg2.setDistanceThreshold(0.015);
	seg2.setAxis(Eigen::Vector3f(0, 0, 1));
	seg2.setEpsAngle(4.0 * M_PI / 180.0);
	seg2.setInputCloud(obstacle);
	
	pcl::PointIndices::Ptr inliers_obs(new pcl::PointIndices);
	pcl::ModelCoefficients::Ptr coef_obs(new pcl::ModelCoefficients);
	seg2.segment(*inliers_obs, *coef_obs);

	pcl::PointCloud<PointT>::Ptr ground_in_obstacle(new pcl::PointCloud<PointT>);
	pcl::PointCloud<PointT>::Ptr true_obstacle(new pcl::PointCloud<PointT>);

	if(!inliers_obs->indices.empty())
	{
    		pcl::ExtractIndices<PointT> extract2;
    		extract2.setInputCloud(obstacle);
    		extract2.setIndices(inliers_obs);
		RCLCPP_INFO(this->get_logger(), "amount inliers: %zu", inliers_obs->indices.size());
  
    		extract2.setNegative(false);
    		extract2.filter(*ground_in_obstacle);

   
    		extract2.setNegative(true);
    		extract2.filter(*true_obstacle);
	}
	else
	{
   
    		*true_obstacle = *obstacle;
	}	

//
	*ground += *ground_in_obstacle; 		

        // ---------- convert to ROS msg ----------
        sensor_msgs::msg::PointCloud2 ground_msg, obstacle_msg;

        pcl::toROSMsg(*ground,ground_msg);
        pcl::toROSMsg(*true_obstacle,obstacle_msg);
        ground_msg.header = msg->header;
        obstacle_msg.header = msg->header;

        ground_pub_->publish(ground_msg);
        obstacle_pub_->publish(obstacle_msg);
        //sensor_msgs::msg::PointCloud2 ground_msg, obstacle_msg;
    }

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr ground_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr obstacle_pub_;
    
    double tilt_roll_deg_ ;
    double tilt_pitch_deg_;
    double tilt_yaw_deg_  ;
};

int main(int argc,char** argv)
{
    rclcpp::init(argc,argv);
    rclcpp::spin(std::make_shared<GroundSegmentationNode>());
    rclcpp::shutdown();
    return 0;
}
