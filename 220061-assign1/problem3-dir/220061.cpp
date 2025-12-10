#include "220061.h"

#include <iostream>
#include <string>
#include <sstream>
#include <queue>
#include <random>
#include <fstream>
#include <type_traits>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <filesystem>
#include <stdexcept>

using namespace std;

// controller class methods
int controller_class::get_num_producer_threads()
{
    return num_producer_threads;
}
int controller_class::get_num_consumer_threads()
{
    return num_consumer_threads;
}
void controller_class::set_num_producer_threads(int num)
{
    num_producer_threads = num;
}
void controller_class::set_num_consumer_threads(int num)
{
    num_consumer_threads = num;
}

// input file class methods
input_file_class::input_file_class(const std::string& path)
{
    input_file_path = path;
    input_file.open(input_file_path);
    file_read_complete = false;
}
int input_file_class::count_lines() 
{
    ifstream file(input_file_path);
    int line_count = 0;
    string line;
    while (getline(file, line))
    {
        line_count++;
    }
    file.close();
    return line_count;
}
void input_file_class::close_file()
{
    input_file.close();
}
bool input_file_class::get_file_read_complete()
{
    return file_read_complete;
}
bool input_file_class::get_next_line(string& line)
{
    if (getline(input_file, line))
    {
        return true;
    }
    return false;
}
void input_file_class::set_file_read_complete(bool value)
{
    file_read_complete = value;
}

// buffer class methods
int buffer_class::get_buffer_size() 
{
    return buffer.size();
}
string buffer_class::read_from_buffer()
{
    string line = buffer.front();
    buffer.pop();
    return line;
}
void buffer_class::write_to_buffer(const string& line)
{
    buffer.push(line);
}

// output file class methods
output_file_class::output_file_class(const string& path)
{
    output_file_path = path;
    namespace fs = std::filesystem;
    fs::path p(output_file_path);
    fs::path dir = p.parent_path();
    if (!dir.empty() && !fs::exists(dir)) {
        fs::create_directories(dir);              
    }
    output_file.open(output_file_path);
}
int output_file_class::count_lines() 
{
    ifstream file(output_file_path);
    int line_count = 0;
    string line;
    while(getline(file, line))
    {
        line_count++;
    }
    file.close();
    return line_count;
}
void output_file_class::close_file()
{
    output_file.close();
}
void output_file_class::write_next_line(const string& line)
{
    output_file << line << endl;
}

int accept_arguments(char** argv, string& input_file_path, int& num_producer_threads, int& min_lines, int& max_lines, int& max_buffer_size, string& output_file_path)
{
    input_file_path = argv[1];
    ifstream input_file(input_file_path);
    if(!input_file.is_open())
    {   cerr << "Error: Could not open input file: " << input_file_path << endl;
        return 1;
    }
    input_file.close();

    num_producer_threads = stoi(argv[2]);
    if(num_producer_threads <= 0)
    {
        cerr << "Error: Number of producer threads must be a positive integer." << endl; 
        return 1;
    }

    min_lines = stoi(argv[3]);
    if(min_lines <= 0)
    {
        cerr << "Error: Minimum number of lines must be a positive integer." << endl;
        return 1;
    }

    max_lines = stoi(argv[4]);
    if(max_lines < min_lines)
    {
        cerr << "Error: Maximum number of lines must be greater than or equal to minimum number of lines." << endl;
        return 1;
    }

    max_buffer_size = stoi(argv[5]);
    if(max_buffer_size <= 0)
    {
        cerr << "Error: Buffer size must be a positive integer." << endl;
        return 1;
    }

    output_file_path = argv[6];
    if(input_file_path == output_file_path)
    {
        cerr << "Error: Input and output file paths must be different." << endl;
        return 1;
    }

    return 0;
}

int producer_read(input_file_class& input_file_object, buffer_class& buffer_object, controller_class& controller_object,int max_lines, int min_lines, int max_buffer_size)
{
    queue<string> line_queue;

    while(true)
    {
        // check if the thread needs to stay alive
        unique_lock<mutex> input_file_lock(input_file_object.input_file_mutex);
        bool file_read_complete = input_file_object.get_file_read_complete();
        if(file_read_complete)
        {
            unique_lock<mutex> controller_lock(controller_object.producer_threads_mutex);
            int current_producer_threads = controller_object.get_num_producer_threads();
            current_producer_threads--;
            controller_object.set_num_producer_threads(current_producer_threads);
            return 0;
        }
        input_file_lock.unlock();

        srand(static_cast<unsigned>(time(nullptr)));
        int num_lines = min_lines + rand() % (max_lines - min_lines + 1);
        int lines_to_process = num_lines;

        // read lines from input buffer
        unique_lock<mutex> input_file_lock2(input_file_object.input_file_mutex);
        for(int i = 0; i < lines_to_process; i++)
        {
            string line;
            bool line_read = input_file_object.get_next_line(line);
            if(!line_read)
            {
                input_file_object.set_file_read_complete(true);
                break;
            }
            line_queue.push(line);
        }
        input_file_lock2.unlock();

        lines_to_process = line_queue.size();


        // first acquire the buffer write mutex, then the buffer read mutex 
        unique_lock<mutex> buffer_write_lock(buffer_object.buffer_write_mutex);
        unique_lock<mutex> buffer_read_lock(buffer_object.buffer_read_mutex);
        for(int i = 0; i < lines_to_process; i++)
        {
            buffer_object.buffer_read_cv.wait(buffer_read_lock, [&buffer_object, max_buffer_size]() {
                return buffer_object.get_buffer_size() < max_buffer_size;
            });
            string line = line_queue.front();
            line_queue.pop();
            buffer_object.write_to_buffer(line);
        }
        buffer_read_lock.unlock();
        buffer_object.buffer_read_cv.notify_all();
        buffer_write_lock.unlock();
    }
    
}

int consumer_write(buffer_class& buffer_object, output_file_class& output_file_object, controller_class& controller_object)
{
    while(true)
    {
        unique_lock<mutex> controller_lock(controller_object.consumer_threads_mutex);
        unique_lock<mutex> buffer_lock(buffer_object.buffer_read_mutex);
        int current_producer_threads = controller_object.get_num_producer_threads();
        int current_buffer_size = buffer_object.get_buffer_size();
        if (current_producer_threads <= 0 && current_buffer_size == 0)
        {
            int current_consumer_threads = controller_object.get_num_consumer_threads();
            current_consumer_threads--;
            controller_object.set_num_consumer_threads(current_consumer_threads);
            return 0;
        }
        buffer_lock.unlock();
        controller_lock.unlock();
        
        unique_lock<mutex> output_file_lock(output_file_object.output_file_mutex);
        unique_lock<mutex> buffer_read_lock(buffer_object.buffer_read_mutex);
        current_buffer_size = buffer_object.get_buffer_size();
        for(int i = 0; i < current_buffer_size; i++)
        {
            string line = buffer_object.read_from_buffer();
            output_file_object.write_next_line(line);
        }
        buffer_read_lock.unlock();
        buffer_object.buffer_read_cv.notify_all();
        output_file_lock.unlock();
    }
}

int main(int argc, char** argv)
{
    // --- Argument validation ---
    if(argc < 7)
    {
        cerr << "Wrong number of arguments. Expected 6 arguments." << endl;
        cerr << "Usage: " << argv[0] << " <input_file_path> <number_of_producer_threads> <min_num_of_lines> <max_num_of_lines> <buffer_size> <output_file_path>" << endl;
        return 1;
    }

    int num_producer_threads;
    int num_consumer_threads;
    int min_lines;
    int max_lines;
    int max_buffer_size;
    string input_file_path;
    string output_file_path;
    int argument_check = accept_arguments(argv, input_file_path, num_producer_threads, min_lines, max_lines, max_buffer_size, output_file_path);
    if(argument_check != 0)
    {
        cerr << "Error in argument validation." << endl;
        return argument_check;
    }
    num_consumer_threads = max(1, num_producer_threads/2);






    // --- Program execution ---

    controller_class controller_object;
    input_file_class input_file_object(input_file_path);
    buffer_class buffer_object;
    output_file_class output_file_object(output_file_path);

    controller_object.set_num_producer_threads(num_producer_threads);
    controller_object.set_num_consumer_threads(num_consumer_threads);

    vector<thread> producer_threads;
    for(int i = 0; i < num_producer_threads; i++)
    {
        producer_threads.emplace_back(producer_read, ref(input_file_object), ref(buffer_object), ref(controller_object), max_lines, min_lines, max_buffer_size);
    }   
    vector<thread> consumer_threads;
    for(int i = 0; i < num_consumer_threads; i++)
    {
        consumer_threads.emplace_back(consumer_write, ref(buffer_object), ref(output_file_object), ref(controller_object));
    }   

    for (int i = 0; i < num_producer_threads; i++)
    {
        producer_threads[i].join();
    }
    for (int i = 0; i < num_consumer_threads; i++)
    {
        consumer_threads[i].join();
    }


    

    // --- Cleanup ---
    input_file_object.close_file();
    output_file_object.close_file();

    return 0;
}

