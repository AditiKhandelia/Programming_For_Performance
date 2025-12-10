#include <string>
#include <queue>
#include <fstream>
#include <mutex>
#include <condition_variable>
#include <atomic>

// classes 
class controller_class
{
    private:
        std::atomic<int> num_producer_threads;
        std::atomic<int> num_consumer_threads;

    public:
        std::mutex producer_threads_mutex;
        std::mutex consumer_threads_mutex;


        controller_class() = default;
        ~controller_class() = default;

        int get_num_producer_threads() ;
        int get_num_consumer_threads() ;

        void set_num_producer_threads(int num);
        void set_num_consumer_threads(int num);
};


class input_file_class
{
    private:
        std::string input_file_path;
        std::ifstream input_file;
        std::atomic<bool> file_read_complete;

    public:
        std::mutex input_file_mutex;
        std::condition_variable input_file_cv;

        explicit input_file_class(const std::string& path);
        ~input_file_class() = default;

        int count_lines();
        void close_file();

        bool get_file_read_complete();
        bool get_next_line(std::string& line); // assumes caller holds input_file_mutex

        void set_file_read_complete(bool value);
};


class buffer_class
{
    private:
        std::queue<std::string> buffer;

    public:
        std::mutex buffer_write_mutex;
        std::condition_variable buffer_write_cv;

        std::mutex buffer_read_mutex;
        std::condition_variable buffer_read_cv;

        int get_buffer_size();
        std::string read_from_buffer();               // assumes caller holds buffer_read_mutex
        void write_to_buffer(const std::string& line);// assumes caller holds buffer_write_mutex and buffer_read_mutex
};


class output_file_class
{
    private:
        std::string output_file_path;
        std::ofstream output_file;

    public:
        std::mutex output_file_mutex;
        std::condition_variable output_file_cv;

        explicit output_file_class(const std::string& path);
        ~output_file_class() = default;

        int count_lines();
        void close_file();
        void write_next_line(const std::string& line); // assumes caller holds output_file_mutex
};


// utility functions
int accept_arguments(char** argv, std::string& input_file_path, int& num_producer_threads, int& min_lines, int& max_lines, int& max_buffer_size, std::string& output_file_path);

// producer thread function
int producer_read(input_file_class& input_file_object, buffer_class& buffer_object, controller_class& controller_object,int max_lines, int min_lines, int max_buffer_size);

// consumer thread function
int consumer_write(buffer_class& buffer_object, output_file_class& output_file_object, controller_class& controller_object);
