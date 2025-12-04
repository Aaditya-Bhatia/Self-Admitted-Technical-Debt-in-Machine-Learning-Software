package detector_SATD;


import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.io.File;
import java.io.FileNotFoundException;
import java.util.Scanner;

import javax.swing.JOptionPane;

import com.opencsv.CSVWriter;

import satd_detector.core.utils.SATDDetector;

public class MainClass {
	
	// this method gets SATD for each record comment
	public static String getSATD(SATDDetector detector1, String comment ) {
		boolean result = detector1.isSATD(comment);
		return String.valueOf(result);
	}
	
	// Main Class start
	public static void main(String[] args) throws IOException {
		
		// INITIALIZING SATD
		SATDDetector detector1 = new SATDDetector();
		System.out.println(getSATD(detector1, "this is a normal text"));
		System.out.println(getSATD(detector1, "This is an ugly implementation."));
		System.out.println("Processing for all");
		
		
		// READING CSV FILE
		String filePath = "/Users/aadityabhatia/Documents/GitHub/0SATDResearch/NON_Data/RQ1_NON_comments.csv";
		String out_file_Path = "/Users/aadityabhatia/Documents/GitHub/0SATDResearch/NON_Data/RQ1_NON_comments_SATD.csv";

        
		//       this is for writer
        File file = new File(out_file_Path); 
	    try { 
	        // create FileWriter object with file as parameter 
	        FileWriter outputfile = new FileWriter(file); 
	  
	        // create CSVWriter object filewriter object as parameter 
	        CSVWriter writer = new CSVWriter(outputfile); 
	  
	        // adding header to csv 
	        String[] header = { "text", "isSATD", "line_no", "is_multi", "file" }; 
	        writer.writeNext(header); 

	        
	        
	        
        // this is for reader
		int process_count = 0;
		BufferedReader br = null;
        String line = "";
        String cvsSplitBy = ",";

        try {

            br = new BufferedReader(new FileReader(filePath));
            while ((line = br.readLine()) != null) {

                // use comma as separator
                String[] values = line.split(cvsSplitBy);
                
				//getting comment
				String comment1 = values[0];
								
				// getting the values of SATD
				String isSATD = getSATD(detector1, comment1);
				
				// getting line_no
				String line_no = values[1];
	
				// getting file from which comment extracted
				String is_multi = values[2];
	
				// getting file from which comment extracted
				String file1 = values[3];
				
				// saving the records as a new csv file				
				String[] csv_writer_string = { comment1, isSATD, line_no, is_multi, file1 }; 
		        writer.writeNext(csv_writer_string); 
		
				process_count ++;
				if (process_count % 10000 == 0) { 
					System.out.println(process_count);
				} // this is for inner csv writer
				
                
            }

        } catch (FileNotFoundException e) { // this is for outer csv reader
            e.printStackTrace();
        } 
        
        
        System.out.println(process_count+" is the final count");  
        writer.close(); 
    } 
    catch (IOException e) { 
        e.printStackTrace(); 
    } 
    
	}
}