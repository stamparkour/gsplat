#include <iostream>
//#include <gsplat/vulkan.h>
#include <gsplat/vulkan/vulkan2.h>
#include <gsplat/vulkan/memory.h>
#include <gsplat/core/read_file.h>
#include <gsplat/data/database.h>
#include <gsplat/train/shader_store.h>
#include <gsplat/train.h>

using namespace gsplat::vulkan;
using namespace stamp::task;

coroutine<void> co_main(int argc, char** argv) {
	//std::vector<int> vec1{
	//	{1,2,3,4,5}
	//};
	//buffer b = std::move(co_await buffer::from_vector(vec1));
	//co_await b.resize(sizeof(int) * 20);
	//co_await b.resize(sizeof(int) * 10);
	//co_await b.resize(sizeof(int) * 15);
	//std::vector<int> vec2 = co_await b.to_vector<int>();

	std::string path;
	if (argc <= 1) path = R"(I:\projects\3DGS\testset)";

	// load database
	std::cout << "loading dataset" << std::endl;
	gsplat::data::database db = gsplat::data::database::colmap(path);

	glm::vec4 intrinsics{
		db.image_set().data()[0].pose().fx,
		db.image_set().data()[0].pose().fy,
		db.image_set().data()[0].pose().cx,
		db.image_set().data()[0].pose().cy,
	};

	std::cout << "loading shaders" << std::endl;
	// load shaders
	gsplat::train::shader_store shaders{std::string{"shaders"}};

	std::cout << "training!" << std::endl;

	co_await gsplat::train::train(&shaders, &db, gsplat::train::train_settings{
		.epochs = 300,
		.images_per_step = 5,            // images whose gradients add up before one apply_gradient
		.learning_rate = 4.0f,         // plain SGD, so this depends on the scene
		.near_plane = 0.2f,
		.background{1, 1, 1, 1},   // rgb, 0..1
		.intrinsics = intrinsics,   // fx, fy, cx, cy in pixels of the loaded images. TODO: cameras.txt, once the database loads it
		.export_png_path = path + "/out/",
		.export_ply_path = path + "/out/",
		.modify_interval = 20
	});
	co_return;
}

int main(int argc, char** argv) {
    vulkan_context_config cfg = {
        .project_name = "gsplat",
        .major_version = 1,
        .minor_version = 0,
        .patch_version = 0
    };
    vulkan_context ctx{cfg};
	vulkan_memory_manager memory{};

	co_main(argc, argv).resume();
	

    compute_shader_config shader_conf = {"calc_covariance.slang.spv", "", 2};
    compute_shader shader{shader_conf};

	// init context
	/*vulkan_context_old context{};

	auto my_physical_device = context.device_collection_sort([](const physical_device* v) -> int {
		int score = 0;
		auto properties = v->device_properties_vulkan();
		auto features = v->device_features_vulkan();
		if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 10;
		return score;
	}).front();
	auto my_queue_family_collection = my_physical_device->queue_families().sort([](const VkQueueFamilyProperties* v) -> int {
		int score = 0;
		if (!(v->queueFlags & VK_QUEUE_COMPUTE_BIT)) return -1;
		// if (!(v->queueFlags & VK_QUEUE_TRANSFER_BIT)) return -1; // implicit from VK_QUEUE_COMPUTE_BIT
		return score;
	}).resize(1);
	auto my_logical_device = my_physical_device->create_logical_device(my_queue_family_collection);
	gsplat::vulkan::command_queue* my_queue = &my_logical_device->queue_collection().at(0);

	std::string path;
	if (argc <= 1) path = R"(I:\projects\3DGS\testset)";


	// load database
	std::cout << "loading dataset" << std::endl;
	gsplat::data::database db = gsplat::data::database::colmap(path, my_queue);
	
	glm::vec4 intrinsics{
		db.image_set().data()[0].pose().fx,
		db.image_set().data()[0].pose().fy,
		db.image_set().data()[0].pose().cx,
		db.image_set().data()[0].pose().cy,
	};

	std::cout << "loading shaders" << std::endl;
	// load shaders
	gsplat::train::shader_store shaders{std::string{"shaders"}, &db, my_queue};

	std::cout << "training!" << std::endl;

	gsplat::train::train(&shaders, &db, my_queue, gsplat::train::train_settings{
		.epochs = 300,
		.images_per_step = 5,            // images whose gradients add up before one apply_gradient
		.learning_rate = 10.0f,         // plain SGD, so this depends on the scene
		.near_plane = 0.2f,
		.background{0, 0, 0, 0},   // rgb, 0..1
		.intrinsics = intrinsics,   // fx, fy, cx, cy in pixels of the loaded images. TODO: cameras.txt, once the database loads it
		.export_path = path + "/out/"
	});*/
}
